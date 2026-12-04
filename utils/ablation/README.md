# Ablation analysis

Replace `<…>` placeholders; script paths are relative to the repository root.

## Dice plots

Compares W&B exports by ablation and noise level. Each NST iteration includes only seeds with all expected epochs; plots show the best Dice averaged across seeds. Missing iterations carry forward the last available value (`x`, `n=0`); leading gaps remain empty. Requires `pandas`, `numpy`, and `matplotlib`.

```bash
python utils/ablation/plot_ablation_dice.py "<CSV_PATH>" --save "<PLOT_PATH>"
```

| Argument | Description / default |
| --- | --- |
| `csv` | CSV file or directory; combines all directly contained `*.csv` files by validation step. |
| `--epochs-per-iteration N` | Expected epochs per iteration; default: `50`. |
| `--save FILE` | Saves as PNG/PDF/SVG in addition to displaying the plot. |
| `--show-counts` | Shows the number of complete seeds per iteration. |
| `--show-values` | Shows Dice values to six decimal places. |
| `--show-variance` | ±1 sample standard deviation at the epoch with the best mean Dice; requires at least two complete seeds. Overall bars use the spread from their best iteration. |
| `--max-iteration N` | Includes only NST iterations 1 through N in plots and the summary; default: all. |
| `-h`, `--help` | Shows help. |

## Download and prepare images

Workflow: generate a file list with `find` on the cluster, download it with `scp`, download images with `rclone`, and merge them with `prepare_ablation_images.py`. Includes all ablations, seeds, and iterations, including backup directories.

### 1. Configure rclone (once)

Requires local installations of rclone and OpenSSH, plus a working `<SSH_ALIAS>` with a loaded key and a verified host key. In `rclone.conf`:

```ini
[<RCLONE_REMOTE>]
type = sftp
ssh = ssh -o BatchMode=yes -o StrictHostKeyChecking=yes <SSH_ALIAS>
known_hosts_file = none
shell_type = unix
```

| Setting | Description |
| --- | --- |
| `[<RCLONE_REMOTE>]`, `type = sftp` | Remote name of your choice and transfer protocol. |
| `ssh = ssh … <SSH_ALIAS>` | Uses the existing OpenSSH alias. |
| `BatchMode=yes` | Disables interactive password/passphrase prompts. |
| `StrictHostKeyChecking=yes` | Accepts only known host keys. |
| `known_hosts_file = none` | OpenSSH handles host key verification here. |
| `shell_type = unix` | Unix shell on the cluster. |

### 2. Generate the file list on the cluster (Bash)

```bash
cd "<CLUSTER_ABLATION_PATH>"

find \
    supervised/*/seed_*/{val_images,prediction,pseudo_label} \
    noisy_student/*/seed_*/iteration/*/{val_images,prediction,pseudo_label} \
    -type f > files.txt
```

| Argument / expression | Description |
| --- | --- |
| `<CLUSTER_ABLATION_PATH>` | Absolute cluster path to the directory containing `supervised` and `noisy_student`. |
| `supervised/*/seed_*/{…}` | The three image directories for all supervised ablations and seeds. |
| `noisy_student/*/seed_*/iteration/*/{…}` | The three image directories for all NST iterations, including backups. |
| `-type f` | Only regular files; searches the selected directories recursively. |
| `> files.txt` | Writes relative file paths to the list; replaces an existing list. |

Optional: `wc -l files.txt` counts the entries.

### 3. Download the file list and images (PowerShell)

```powershell
$remote = "<CLUSTER_ABLATION_PATH>"
$scp_alias = "<SSH_ALIAS>"
$rclone_remote = "<RCLONE_REMOTE>"
scp "${scp_alias}:$remote/files.txt" "./files.txt"

rclone copy "${rclone_remote}:$remote" "<LOCAL_ABLATION_PATH>" `
    --files-from-raw "./files.txt" `
    --no-traverse `
    --size-only `
    --transfers 8 `
    --checkers 16 `
    --sftp-disable-hashcheck `
    --progress
```

| Argument | Description |
| --- | --- |
| `scp SOURCE DESTINATION` | Downloads `files.txt` via the SSH alias to the current local directory. |
| `rclone copy SOURCE DESTINATION` | Downloads images with their directory structure; does not delete local files. |
| `$remote` | The same absolute cluster path as in step 2. |
| `$scp_alias` | SSH alias from step 1. `${scp_alias}` separates the variable name from the colon. |
| `$rclone_remote` | Name of the configured rclone remote from step 1, without a colon. |
| `<LOCAL_ABLATION_PATH>` | Local destination directory for the images. |
| `--files-from-raw ./files.txt` | Uses the file list without interpreting filter syntax. |
| `--no-traverse` | Avoids listing the entire destination; checks files directly using the list. |
| `--size-only` | Skips files of the same size; does not detect content changes if the size is unchanged. |
| `--transfers 8` | Eight parallel downloads. |
| `--checkers 16` | 16 parallel file checks. |
| `--sftp-disable-hashcheck` | Disables additional checksum queries. |
| `--progress` | Shows progress. |

After `Ctrl+C`, run the `rclone copy` command again. Repeat steps 2–3 for new cluster results. The file list avoids recursive SFTP searches; individual file queries are still required.

### 4. Prepare the downloaded images

Requires Python ≥ 3.10 with no additional packages. Creates a new copy and merges backup image directories into their numeric iteration; ablations and seeds remain separate. The source remains unchanged.

```powershell
python utils/ablation/prepare_ablation_images.py "<LOCAL_ABLATION_PATH>" "<PREPARED_ABLATION_PATH>"
```

| Argument | Description |
| --- | --- |
| `source` | Downloaded ablation directory containing `supervised` and `noisy_student`. |
| `destination` | New destination directory outside the source; must not already exist. |
| `-h`, `--help` | Shows help. |

| Backup image directory | Rule for files with the same relative path |
| --- | --- |
| `val_images`, `prediction`, `pseudo_label` | Current files take precedence; backups only fill missing files, starting with the newest backup. |

Recognized backup directories are merged into `iteration/N` in the copy; only their three image directories are included. Other source data is copied. After an interrupted run, choose a new destination directory.
