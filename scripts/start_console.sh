#!/usr/bin/env bash
# Build the shadcn/ui console, then serve it and the API from one FastAPI process.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB_DIR="${ROOT_DIR}/web"
BUILD_FRONTEND=1
SERVICE_ARGS=()

usage() {
  cat <<'USAGE'
用法: scripts/start_console.sh [--skip-build] [predict serve live 参数...]

自动执行:
  1. npm ci              按 package-lock.json 安装前端依赖
  2. npm run build       构建 web/dist
  3. predict serve live  在同一个 FastAPI 进程中提供 API 与 /console/

选项:
  --skip-build  跳过 npm ci / 前端构建，直接使用已有 web/dist
  -h, --help    显示此帮助

示例:
  # 本机只读启动，不加载钱包、不创建交易执行器
  scripts/start_console.sh --probe --port 8000 --data-dir data/live

  # 已有前端构建时快速重启
  scripts/start_console.sh --skip-build --probe --port 8000 --data-dir data/live

  # 非本机监听必须提供 token；token 也可从 PREDICT_API_TOKEN 或 .env 读取
  scripts/start_console.sh --host 0.0.0.0 --port 8000 --api-token <TOKEN>

  # 真实资金下单仍须显式确认，脚本不会默认开启
  scripts/start_console.sh --execute --yes --port 8000

其余参数原样传给 `predict serve live`。浏览器访问 http://<host>:<port>/console/。
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-build)
      BUILD_FRONTEND=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      SERVICE_ARGS+=("$1")
      shift
      ;;
  esac
done

if ! command -v uv >/dev/null 2>&1; then
  echo "错误: 未找到 uv，请先安装并确保 uv 在 PATH 中。" >&2
  exit 1
fi

cd "${ROOT_DIR}"

if [[ "${BUILD_FRONTEND}" == "1" ]]; then
  if ! command -v npm >/dev/null 2>&1; then
    echo "错误: 构建前端需要 Node.js 与 npm，请安装后重试；已有构建时可使用 --skip-build。" >&2
    exit 1
  fi
  if [[ ! -f "${WEB_DIR}/package-lock.json" ]]; then
    echo "错误: 缺少 web/package-lock.json，无法执行可复现安装。" >&2
    exit 1
  fi
  echo "[1/3] 安装前端依赖"
  npm --prefix "${WEB_DIR}" ci
  echo "[2/3] 构建控制台静态资源"
  npm --prefix "${WEB_DIR}" run build
else
  echo "[1/3] 跳过前端依赖安装"
  echo "[2/3] 跳过前端构建"
fi

if [[ ! -f "${WEB_DIR}/dist/index.html" ]]; then
  echo "错误: 缺少 web/dist/index.html。请去掉 --skip-build 后重试。" >&2
  exit 1
fi

# exec keeps Ctrl+C and service signals attached to FastAPI. Never log SERVICE_ARGS,
# because callers may deliberately pass --api-token on the command line.
echo "[3/3] 启动 FastAPI 与 Predict Console (/console/)"
exec uv run predict serve live "${SERVICE_ARGS[@]}"
