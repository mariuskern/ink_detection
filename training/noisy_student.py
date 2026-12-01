from pathlib import Path
from datetime import datetime
import copy
import gc
import shutil
from contextlib import contextmanager, nullcontext

import torch
from torch.optim.swa_utils import AveragedModel
from omegaconf import OmegaConf
from hydra import compose
from hydra.core.hydra_config import HydraConfig
from omegaconf import open_dict

from training.utils import fit
from training.logging import LoggingManager
from training.seed import seed_everything
from utils.predict import predict
from utils.postprocess import postprocess_prediction
from utils.save import save_predictions_as_images, save_predictions_as_zarr
from utils.device import get_device
from data.builder import build_dataset, build_train_dataset, build_sampler, build_dataloader, build_augmentation
from data.builder import validate_training_data
from training.batchnorm import update_batchnorm_statistics
from training.precision import parse_precision
from utils.load_model import load_model_from_checkpoint
from utils.teacher_checkpoints import resolve_teacher_checkpoint_groups, save_teacher_selection


@contextmanager
def _iteration_caches(cfg):
    """Isolate disk caches and release process-local state between students.

    fresh_cache is an internal PyTorch API: it clears registered Inductor
    caches and owns only its temporary directory, never shared job caches.
    Loaded Windows binaries may remain on disk until the process exits.
    """

    if not cfg.train.compile_clear_caches:
        yield
        return

    compiled = cfg.train.compile

    if compiled:
        from torch._inductor.utils import fresh_cache

    def release():
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()

        if compiled:
            torch.compiler.reset()

        gc.collect()

        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    release()

    with fresh_cache() if compiled else nullcontext():
        try:
            yield
        finally:
            release()
            
    print("  Cache cleanup complete (compiler state and unused CUDA memory).")


def train_noisy_student(cfg, logger):
    validate_training_data(cfg)

    output_dir = Path(cfg.path.output_dir)

    tmp_dir = Path(cfg.path.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    pseudo_data_dir = tmp_dir / "pseudo_data"
    pseudo_data_dir.mkdir(parents=True, exist_ok=True)

    start_iteration = cfg.train.get("start_iteration", 0)
    teacher_checkpoint = cfg.train.get("teacher_checkpoint")

    if not 0 <= start_iteration < cfg.train.iterations:
        raise ValueError("train.start_iteration must be >= 0 and < train.iterations")
    
    if start_iteration > 0 and not teacher_checkpoint:
        raise ValueError("train.teacher_checkpoint is required when train.start_iteration > 0")
    
    if teacher_checkpoint and start_iteration == 0:
        raise ValueError("train.teacher_checkpoint requires train.start_iteration > 0")

    resuming = cfg.train.get("resume_output_dir", "auto") not in {None, "auto"}
    if teacher_checkpoint:
        previous_iteration = start_iteration - 1

        teacher_groups = resolve_teacher_checkpoint_groups(teacher_checkpoint, start_iteration, cfg.train.teacher, cfg.train.checkpoint, resume=resuming)

        teacher_groups = backup_iteration_directories(output_dir, tmp_dir, previous_iteration, teacher_groups)

        print(f"\n{'=' * 64}\nNoisy Student | Resume: restore teacher from iteration {previous_iteration}\n{'=' * 64}")

        cfg_previous_iteration = _get_config_for_iteration(cfg, previous_iteration)

        with _iteration_caches(cfg_previous_iteration):
            teacher_paths = prepare_teacher_checkpoints(cfg_previous_iteration, teacher_groups, output_dir / "iteration" / str(previous_iteration), resume=resuming)

            generate_pseudo_labels(
                cfg_previous_iteration,
                teacher_paths,
                previous_iteration,
                output_dir / "iteration" / str(previous_iteration),
                tmp_dir / "iteration" / str(previous_iteration),
                get_device(cfg_previous_iteration),
                pseudo_data_dir,
            )

    for iteration in range(start_iteration, cfg.train.iterations):
        print(f"\n{'=' * 64}\nNoisy Student | Iteration {iteration} (of 0..{cfg.train.iterations - 1})\n{'=' * 64}")
        cfg_iteration = _get_config_for_iteration(cfg, iteration)

        with _iteration_caches(cfg_iteration):
            if cfg_iteration.train.seed is not None:
                iteration_seed = cfg_iteration.train.seed + iteration
                seed_everything(iteration_seed)
                print(f"  Seed:      {iteration_seed}")

            output_dir_iteration = output_dir / "iteration" / str(iteration)
            tmp_dir_iteration = tmp_dir / "iteration" / str(iteration)

            if start_iteration > 0:
                backup_iteration_directories(output_dir, tmp_dir, iteration)

            device = get_device(cfg_iteration)

            # Training
            result = fit(
                cfg_iteration,
                logger,
                output_dir=output_dir_iteration,
                pseudo_label_version=iteration - 1 if iteration > 0 else None,
                iteration=iteration,
                augmentation=cfg_iteration.train.student.aug,
                device=device,
                pseudo_data_dir=pseudo_data_dir,
            )

            # Catalog every retained set before selecting the teacher ensemble.
            save_teacher_selection(result.top_checkpoints, "top_k_checkpoints.json")
            save_teacher_selection(result.swa_checkpoints, "swa_checkpoints.json")

            checkpoint_paths = get_checkpoint_paths(cfg_iteration, result, pseudo_label_version=iteration - 1 if iteration > 0 else None, pseudo_data_dir=pseudo_data_dir)
            print(f"\n  Teacher: {len(checkpoint_paths)} checkpoint(s)")
            for path in checkpoint_paths:
                print(f"    {path}")

            if cfg_iteration.train.get("predict"):
                save_predictions(cfg_iteration, checkpoint_paths, output_dir_iteration, tmp_dir_iteration, device, logger=logger)

            generate_pseudo_labels(cfg_iteration, checkpoint_paths, iteration, output_dir_iteration, tmp_dir_iteration, device, pseudo_data_dir, logger=logger)

            if logger is not None:
                logger.save_iteration(iteration + 1)

            print(f"  Iteration {iteration} complete.")


def backup_iteration_directories(output_dir, tmp_dir, iteration, groups=None):
    """Back up iteration folders and update the paths in each teacher group."""
    groups = [([Path(path).resolve() for path in paths], mode, name) for paths, mode, name in (groups or [])]

    for root in (output_dir, tmp_dir):
        root = Path(root).resolve()
        directory = (root / "iteration" / str(iteration)).resolve()
        directory.relative_to(root)

        if not directory.exists():
            continue

        backup = directory.with_name(f"{directory.name}_backup_{datetime.now():%Y%m%d_%H%M%S_%f}")
        directory.rename(backup)
        for paths, _, _ in groups:
            for index, path in enumerate(paths):
                if path.is_relative_to(directory):
                    paths[index] = backup / path.relative_to(directory)
        print(f"  Backup:    {backup}")

    return groups


def generate_pseudo_labels(cfg, checkpoint_paths, iteration, output_dir, tmp_dir, device, pseudo_data_dir, *, logger=None):
        print(f"\n  Pseudo labels | teacher iteration {iteration} | {len(checkpoint_paths)} checkpoint(s)")

        logging_manager = LoggingManager(logger)

        # Reset here so a resumed run reproduces the same TTA and loader randomness.
        if cfg.train.seed is not None:
            seed_everything(cfg.train.seed + iteration)

        # transform = build_augmentation(cfg.train.teacher.aug) if cfg.train.teacher.aug is not None else None
        transforms = []
        if cfg.train.teacher.aug is not None:
            for variant in cfg.train.teacher.aug.variants:
                transforms.append(build_augmentation(variant))
        # predict_dataset = build_dataset(cfg, cfg.train.unlabeled, min_mask_fraction=0.0, transform=transform)
        predict_dataset = build_dataset(cfg, cfg.train.unlabeled, use_as_unlabeled=False, pseudo_label_version=None, transform=None, split="train" if cfg.train.use_validation_mask else None, use_mask_refinement=False, use_label_refinement=False)
        predict_loader = build_dataloader(cfg, predict_dataset, None, batch_size=cfg.dataloader.get("predict_batch_size"))

        global_metrics = None

        for prediction in predict(cfg, checkpoint_paths, predict_loader, device=device, transforms=transforms, tta_num=cfg.train.teacher.tta_num, cache_dir=tmp_dir):
            if prediction.metrics is not None:
                global_metrics = prediction.metrics["global"]

                logging_manager.log_dict_once("metrics_unlabeled", {
                    f"per_segment/{prediction.segment}/{name}": value
                    for name, value in prediction.metrics.items() if name != "global"
                })

            # results = predict(model, predict_loader, device=device)
            # # results = predict(model, predict_loader, device=device, tta_transform=transform, tta_num=cfg.train.refinement.tta_num)

            prediction = postprocess_prediction(cfg, prediction)

            save_predictions_as_images(
                output_dir,
                [prediction],
                save_probability=True,
                save_probability_masked=True,
                save_confidence=True,
                save_uncertainty=True,
                save_label=True,
                save_mask=True,
                save_probability_not_refined=True,
                save_label_not_refined=True,
                save_mask_not_refined=True,
                save_confidence_kde=True,
                save_uncertainty_kde=True,
            )

            save_predictions_as_zarr(
                pseudo_data_dir,
                [prediction],
                iteration,
                save_probability=True,
                save_label=True,
                save_mask=True,
            )

        if global_metrics is not None:
            logging_manager.log_dict_once("metrics_unlabeled", global_metrics)

        print(f"  Pseudo labels saved: {pseudo_data_dir} (version {iteration})")


def save_predictions(cfg, checkpoint_paths, output_dir, tmp_dir, device, *, logger=None):
        print(f"\n  Export predictions | {len(checkpoint_paths)} checkpoint(s)")

        logging_manager = LoggingManager(logger)

        # transforms = []
        # if cfg.train.teacher.aug is not None:
        #     for variant in cfg.train.teacher.aug.variants:
        #         transforms.append(build_augmentation(variant))
        # predict_dataset = build_dataset(cfg, cfg.train.unlabeled, transform=None, split="train" if cfg.train.use_validation_mask else None)

        predict_dataset = build_dataset(cfg, cfg.train.predict, use_as_unlabeled=False, pseudo_label_version=None, transform=None, split=None, use_mask_refinement=False, use_label_refinement=False)
        predict_loader = build_dataloader(cfg, predict_dataset, None, batch_size=cfg.dataloader.get("predict_batch_size"))

        global_metrics = None

        # for prediction in predict(model, predict_loader, device=device, transforms=transforms, tta_num=cfg.train.refinement.tta_num, cache_dir=output_dir / "tmp"):
        for prediction in predict(cfg, checkpoint_paths, predict_loader, device=device, transforms=None, tta_num=1, cache_dir=tmp_dir):
            if prediction.metrics is not None:
                global_metrics = prediction.metrics["global"]

                logging_manager.log_dict_once("metrics_predict", {
                    f"per_segment/{prediction.segment}/{name}": value
                    for name, value in prediction.metrics.items() if name != "global"
                })
            
            results = [prediction]

            save_predictions_as_images(
                output_dir,
                results,
                save_probability=True,
            )

        if global_metrics is not None:
            logging_manager.log_dict_once("metrics_predict", global_metrics)


def prepare_teacher_checkpoints(cfg, groups, output_dir, *, resume=False):
    """Preserve raw catalogs and document the configured teacher combination.

    Files are copied with their original names. Resume restores the exact saved
    selection, preserving averages, raw checkpoints and catalogs together.
    """

    checkpoint_dir = Path(output_dir) / "checkpoints"

    # A folder resume resolves to the exact saved ensemble, without averaging.
    if resume:
        paths = groups[0][0]
        source_dir = paths[0].parent

        if (source_dir / "teacher_checkpoints.json").is_file() and all(path.parent == source_dir for path in paths):
            shutil.copytree(source_dir, checkpoint_dir)
            selected = [checkpoint_dir / path.name for path in paths]

            save_teacher_selection(selected)

            return selected

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    selected, copied = [], {}

    def copy_checkpoint(path):
        if path not in copied:
            target = checkpoint_dir / path.name

            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Cannot copy checkpoint {path}: destination already exists: {target}")

            shutil.copy2(path, target)
            copied[path] = target

        return copied[path]

    for paths, mode, name in groups:
        raw_paths = [copy_checkpoint(path) for path in paths]

        if name is not None:
            save_teacher_selection(raw_paths, f"{name}_checkpoints.json")

            metadata = paths[0].parent / "checkpoint_potential_maximum_k.json"
            
            if metadata.is_file():
                shutil.copy2(metadata, checkpoint_dir / metadata.name)

        if mode == "average":
            filename = f"{name}_average.pt"

            average_path = checkpoint_dir / filename

            if average_path.exists() or average_path.is_symlink():
                raise FileExistsError(f"Cannot save averaged checkpoint: destination already exists: {average_path}")

            save_average_checkpoint(cfg, paths, average_path)

            selected.append(average_path)
        else:
            selected.extend(raw_paths)

    save_teacher_selection(selected)

    return selected


def get_checkpoint_paths(cfg, result, *, pseudo_label_version=None, pseudo_data_dir=None):
    checkpoint_paths = []

    # if cfg.train.teacher.use_best and result.best_checkpoint:
    #     checkpoint_paths.append(result.best_checkpoint)

    if cfg.train.teacher.use_top_k:
        if not result.top_checkpoints:
            raise ValueError("Top-k teacher enabled, but no Top-k checkpoints available")

        match cfg.train.teacher.top_k_mode:
            case "average":
                top_k_average_path = result.top_checkpoints[0].parent / "top_k_average.pt"
                save_average_checkpoint(
                    cfg, result.top_checkpoints, output_path=top_k_average_path,
                    pseudo_label_version=pseudo_label_version, pseudo_data_dir=pseudo_data_dir,
                )
                checkpoint_paths.append(top_k_average_path)
            case "individual":
                checkpoint_paths.extend(result.top_checkpoints)
            case _:
                raise ValueError(f"Invalid top_k_mode: {cfg.train.teacher.top_k_mode}")

    if cfg.train.teacher.use_swa:
        if not result.swa_checkpoints:
            raise ValueError("SWA teacher enabled, but no SWA checkpoints available")

        match cfg.train.teacher.swa_mode:
            case "average":
                swa_average_path = result.swa_checkpoints[0].parent / "swa_average.pt"
                save_average_checkpoint(
                    cfg, result.swa_checkpoints, output_path=swa_average_path,
                    pseudo_label_version=pseudo_label_version, pseudo_data_dir=pseudo_data_dir,
                )
                checkpoint_paths.append(swa_average_path)
            case "individual":
                checkpoint_paths.extend(result.swa_checkpoints)
            case _:
                raise ValueError(f"Invalid swa_mode: {cfg.train.teacher.swa_mode}")

    if not checkpoint_paths:
        raise ValueError("No teacher checkpoints selected; enable Top-k and/or SWA")

    save_teacher_selection(checkpoint_paths)

    return checkpoint_paths


def save_average_checkpoint(cfg, checkpoint_paths: list[Path], output_path: Path, *, pseudo_label_version=None, pseudo_data_dir=None) -> None:
    if not checkpoint_paths:
        raise ValueError("No checkpoint paths provided.")

    device = get_device(cfg)
    autocast_dtype, _, model_dtype = parse_precision(cfg.train.precision)

    averaged_model = None

    for checkpoint_path in checkpoint_paths:
        loaded_model = load_model_from_checkpoint(cfg=cfg, checkpoint_path=checkpoint_path, model_dtype=model_dtype, device=device)

        if averaged_model is None:
            averaged_model = AveragedModel(loaded_model)
        # Construction copies weights but leaves n_averaged at zero.
        averaged_model.update_parameters(loaded_model)

        del loaded_model

    has_batchnorm = any(
        isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.track_running_stats
        for module in averaged_model.module.modules()
    )

    if len(checkpoint_paths) > 1 and has_batchnorm:
        # Match this iteration's training selection, without stochastic augmentation.
        # In particular, retain refined real masks and never use validation data.
        use_unlabeled_data = pseudo_label_version is not None

        calibration_dataset = build_train_dataset(
            cfg,
            use_unlabeled_data=use_unlabeled_data,
            pseudo_label_version=pseudo_label_version,
            augmentation=None,
            split="train" if cfg.train.use_validation_mask else None,
            pseudo_data_dir=pseudo_data_dir,
            use_mask_refinement=True,
            use_label_refinement=False,
        )

        calibration_sampler = build_sampler(cfg, calibration_dataset, use_unlabeled_data=use_unlabeled_data)
        calibration_loader = build_dataloader(cfg, calibration_dataset, calibration_sampler, shuffle=False)
        
        update_batchnorm_statistics(averaged_model.module, calibration_loader, device, autocast_dtype)

    torch.save(
        {
            "state_dict": averaged_model.module.state_dict(),
            "model_config": OmegaConf.to_container(cfg.model, resolve=True),
        },
        output_path,
    )

    del averaged_model

    # return output_path


def _get_config_for_iteration(cfg, iteration):
    cfg_iteration = copy.deepcopy(cfg)

    if iteration < 0:
        raise ValueError("iteration must be non-negative")

    models = cfg.train.get("model_schedule")

    if models is None:
        print(f"  Model:     {cfg_iteration.model.name} (fixed configuration)")
        return cfg_iteration

    if isinstance(models, str):
        models = [models]

    if not models:
        raise ValueError("train.model_schedule must contain at least one model config name")

    name = models[min(iteration, len(models) - 1)]

    # Replay only explicit model-field overrides, preserving Hydra's syntax.
    # The model group itself is selected by the iteration schedule.
    model_overrides = []
    if HydraConfig.initialized():
        model_overrides = [override for override in HydraConfig.get().overrides.task if override.split("=", 1)[0].lstrip("+~").startswith("model.")]

    # Absolute config paths allow schedules to keep model presets beside ablations.
    # Plain names continue to select presets from the model config group.
    if name.startswith("/"):
        group, preset = name.rsplit("/", 1)
        model_selection = f"+{group.lstrip('/')}@model={preset}"
    else:
        model_selection = f"+model={name}"

    model_cfg = compose(
        config_name=None,
        overrides=[model_selection, *model_overrides],
    ).model

    with open_dict(cfg_iteration):
        cfg_iteration.model = model_cfg

    print(f"  Model:     {name} (architecture: {model_cfg.name})")
    if model_overrides:
        print(f"  Overrides: {', '.join(model_overrides)}")

    return cfg_iteration
