#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> [1/5] 检查运行环境与 Docker Compose v2"
if ! command -v docker >/dev/null 2>&1; then
  echo "未检测到 docker，请先安装 Docker Engine（Ubuntu 可执行：curl -fsSL https://get.docker.com | sh）"
  exit 1
fi
if ! docker compose version >/dev/null 2>&1; then
  echo "未检测到 docker compose v2 插件，请先安装 docker-compose-plugin"
  exit 1
fi

echo "==> [2/5] 校验生产环境变量 .env"
if [ ! -f .env ]; then
  echo "缺少 .env 文件！请先运行 cp .env.example .env 并填写 DEEPSEEK_API_KEY 与 AUTH_PASSWORD"
  exit 1
fi

get_env() {
  local key="$1"
  grep -E "^${key}=" .env | tail -n 1 | cut -d '=' -f2- | tr -d '\r' | sed -e 's/^"//' -e 's/"$//' || true
}

DS_KEY="$(get_env DEEPSEEK_API_KEY)"
AUTH_PW="$(get_env AUTH_PASSWORD)"
BOCHA_KEY="$(get_env BOCHA_API_KEY)"
TAVILY_KEY="$(get_env TAVILY_API_KEY)"

if [ -z "$DS_KEY" ]; then
  echo "错误：.env 中未设置 DEEPSEEK_API_KEY，无法提供真实研报推理服务"
  exit 1
fi
if [ ${#AUTH_PW} -lt 8 ]; then
  echo "安全拦截：公网部署必须设置不少于 8 位的 AUTH_PASSWORD（当前长度 ${#AUTH_PW}），防止被人刷爆 API 额度！"
  exit 1
fi
if [ -z "$BOCHA_KEY" ] && [ -z "$TAVILY_KEY" ]; then
  echo "提示：未配置 BOCHA_API_KEY / TAVILY_API_KEY，联网搜索将自动降级为仅使用 AKShare 官方财报/行情/巨潮公告。"
fi

export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export NPM_REGISTRY="${NPM_REGISTRY:-https://registry.npmmirror.com}"

echo "==> [3/5] 准备目录权限与 Qlib 数据目录"
mkdir -p reports qlib_data/cn_data
if [ ! -f qlib_data/cn_data/calendars/day.txt ]; then
  echo "提示：未检测到 qlib_data/cn_data/calendars/day.txt，容器将先以零依赖模拟器启动；"
  echo "      下载 A 股数据包解压到 ~/alphatrace/qlib_data/cn_data 后将自动切换为真实 pyqlib Alpha158+LightGBM 引擎。"
fi

echo "==> [4/5] 构建并启动 AlphaTrace 生产容器（MongoDB + App）"
if [ -n "${DOMAIN:-}" ]; then
  echo "检测到 DOMAIN=${DOMAIN}，启用 Caddy 自动 HTTPS（80/443）"
  docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml --profile https up -d --build
else
  docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml up -d --build
fi

echo "==> [5/5] 健康检查 http://127.0.0.1:8000/api/session"
for i in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/api/session >/dev/null 2>&1; then
    echo "AlphaTrace 已上线！公网访问地址：http://<你的腾讯云公网IP>:8000"
    echo "查看实时日志：docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml logs -f app"
    exit 0
  fi
  sleep 2
done

echo "警告：服务启动超时，请检查日志：docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml logs app"
exit 1
