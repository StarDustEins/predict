#!/usr/bin/env bash
# 本机一键 CD:与 GitHub deploy workflow 相同的检查与部署步骤。
# 用法: scripts/deploy.sh [--target all] [--dry-run]
set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=0
TARGET="all"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

echo "[1/4] ruff lint"
uv run ruff check predict/ tests/

echo "[2/4] unit tests"
uv run python -m unittest discover -s tests -q

echo "[3/4] bundle dry-run"
uv run python - <<'PY'
import io
import tarfile

from predict.ops.deploy_live import build_bundle

payload = build_bundle()
with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
    names = tar.getnames()
assert not any(n == ".env" or n.endswith("/.env") for n in names)
assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
print(f"bundle ok: {len(names)} files, {len(payload) // 1024} KB")
PY

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[4/4] dry-run 完成,未重启实盘服务"
  exit 0
fi

echo "[4/4] deploy cutover (target=$TARGET)"
uv run predict deploy cutover --target "$TARGET"
