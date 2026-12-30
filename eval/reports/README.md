# Eval reports

Each `.md` file is made from the `.jsonl` files of the same run and is never edited by hand. A report names the commit that ran.

Some of these commits were on a branch that was squash-merged, so a clone of `main` does not have them. This table names the commit on `main` with the same code:

| commit in the report | pull request | commit on `main` | difference in the code, the data and the dependencies |
|---|---|---|---|
| `8ce7cb8` | 21 | `0cef633` | only the settings for the chosen default (`config.py`), which came from this report |
| `81d254b` | 31 | `9682550` | none |
| `68db69d` | 32 | `93a7ced` | none |
| `ce7b956` | 34 | `abae133` | none |
| `4969251` | 35 | `ac95cdd` | none |

To see a difference, get the older commit from its pull request first:

```bash
git fetch origin refs/pull/35/head
git diff 4969251 ac95cdd -- src data tools pyproject.toml uv.lock
```
