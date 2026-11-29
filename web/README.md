# Predict Console

React + TypeScript + Vite + shadcn/ui 前端，直接对接现有 FastAPI 控制面。

## 一键启动（推荐）

在仓库根目录执行：

```bash
./scripts/start_console.sh --probe --port 8000 --data-dir data/live
```

脚本自动运行 `npm ci`、`npm run build`，然后启动 FastAPI，访问 `http://127.0.0.1:8000/console/` 即可。已有最新 `web/dist` 时使用 `./scripts/start_console.sh --skip-build ...` 快速重启。所有 `predict serve live` 参数均可继续追加；真实下单仍需显式传入 `--execute --yes`。

## 本地开发

```bash
# 在仓库根目录启动 FastAPI（示例：只读探针）
uv run predict serve live --probe --port 8000 --data-dir data/live

# 另开终端
cd web
npm install
npm run dev
```

打开 `http://127.0.0.1:5173/console/`。Vite 默认代理到 `http://127.0.0.1:8000`，可用 `PREDICT_API_PROXY` 修改。若 API 配置了 token，在页面右上角“连接设置”中输入；token 仅写入当前标签页的 sessionStorage。

```bash
PREDICT_API_PROXY=http://192.168.1.20:8000 npm run dev
```

## 生产部署

```bash
cd web
npm ci
npm run build
```

随后重启 `predict serve live`，访问 `http://<host>:<port>/console/`。FastAPI 检测到 `web/dist/index.html` 后自动挂载 SPA；没有构建产物时不影响原 API。推荐同源部署，无需 CORS，也无需在浏览器配置 API 地址。

也可在构建时指定 API 源：

```bash
VITE_API_BASE_URL=https://api.example.com npm run build
```

跨源直连需要服务端另行配置精确的 CORS allowlist；不要把带鉴权的控制面直接暴露到公网。

## 功能

- 总览：实盘/影子隔离统计，累计与每日净 PnL、胜率、ROI、最大回撤、标的和版本汇总。
- 订单：多维筛选、排序、分页、CSV、脱敏详情；覆盖 PreOpen、InPlay Taker 与 Maker。
- 策略：独立开关、注额和阈值热更新、恢复 Profile 默认。
- 参数：全局动态参数分组编辑、边界校验、单项恢复默认与审计原因。
- 浅色/深色主题、响应式布局、图表数据表替代视图。

## 验证

```bash
npm run typecheck
npm test
npm run build
```
