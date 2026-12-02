# AlphaTrace 腾讯云上线与公网使用手把手指南

> 本指南对应方案：**腾讯云轻量应用服务器（2C4G Ubuntu）+ DeepSeek 官方 API + 博查 Bocha/Tavily 联网搜索 + IP:8000 + 强登录密码**，并预留了后续绑定域名一键升级 Caddy HTTPS 的能力。

---

## 第一步：选购腾讯云服务器 & 防火墙放行规则

1. 在腾讯云控制台购买 **轻量应用服务器（Lighthouse）**：
   - **配置**：2 核 4G 内存（推荐起步，预留了 `mongo 1G` + `app 2G` 限制，不会 OOM）；系统选 **Ubuntu 22.04 LTS / 24.04 LTS**。
   - **地域**：选择国内城市（如广州 / 上海 / 北京），直接访问 `api.deepseek.com`、`api.bochaai.com` 与东方财富/新浪/巨潮数据源延迟最低。
2. 在腾讯云控制台 **「防火墙」** 选项卡中检查端口：
   - ✅ 放行 **`22`（TCP）**：SSH 登录；
   - ✅ 放行 **`8000`（TCP）**：AlphaTrace Web 访问端口；
   - ⚠️ **严禁放行 `27017`**：MongoDB 只绑定在服务器本机和容器内网，绝不暴露到公网！

---

## 第二步：申请大模型与联网搜索 API Key

1. **DeepSeek 官方大模型 API（必填）**：
   - 登录 [DeepSeek 开放平台](https://platform.deepseek.com/) 创建 API Key 并适当充值（建议先充 10–20 元做调试，单次标准研报约消耗几分钱人民币）。
   - 默认所有角色均使用 `deepseek-chat`；如需将深度推理（`reason`）升级为推理模型，可设置 `LLM_MODEL_REASON=deepseek-reasoner`。
2. **联网新闻与研报线索搜索 API（二选一，推荐博查）**：
   - **方案 A · 博查（Bocha，国内服务器直连首选）**：前往博查开放平台申请 `BOCHA_API_KEY`，中文财经网页结果质量高且国内网络直连极快。
   - **方案 B · Tavily**：如海外节点或习惯用 Tavily，申请 `TAVILY_API_KEY` 填入即可。
   - **暂不填写也可运行**：若两个搜索 Key 都不填，系统会自动降级为仅拉取 AKShare 官方财报、日线行情与巨潮公告（`web.search` 自动跳过而不报错）。

---

## 第三步：上传代码到腾讯云并安装 Docker

SSH 登录你的腾讯云服务器（将 `<IP>` 换成你的公网 IP）：

```bash
ssh ubuntu@<你的腾讯云公网IP>
```

### 1. 安装 Docker Engine & Compose v2（如镜像未自带）

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
newgrp docker
docker compose version
```

> **国内云主机拉取 Docker Hub 加速建议**：如果服务器拉取 `mongo:7` / `python:3.12-slim` / `node:22-alpine` 较慢，可配置腾讯云官方内网容器镜像加速或第三方可用镜像源至 `/etc/docker/daemon.json`，或直接通过 `.env` 的 `NODE_IMAGE` / `PYTHON_IMAGE` 指定镜像前缀。

### 2. 上传本地项目代码到服务器

在**你自己 Mac 电脑终端**执行（排除 `.venv` 和 `node_modules`，镜像内会自动安装，传输只需几秒）：

```bash
rsync -avz --progress \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude 'web/node_modules' \
  --exclude 'web/dist' \
  --exclude '.env' \
  /Users/kylechen/Documents/Github/zhengyan-agent/zhengyan-agent/ \
  ubuntu@<你的腾讯云公网IP>:~/alphatrace/
```

---

## 第四步：填写生产环境 `.env` 并一键部署

回到腾讯云 SSH 终端：

```bash
cd ~/alphatrace
cp .env.example .env
nano .env
```

按以下模板修改 `.env` 中最关键的几项：

```env
DEEPSEEK_API_KEY=sk-你的DeepSeek真实密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com

# 按需放开下面这行，把深度推理与多专家红蓝对抗升级为推理模型
# LLM_MODEL_REASON=deepseek-reasoner

# 联网搜索（推荐填入博查 Key）
SEARCH_PROVIDER=auto
BOCHA_API_KEY=sk-你的博查Key
# TAVILY_API_KEY=tvly-你的TavilyKey

# 公网部署务必设置强密码（>=8位），否则脚本会拦截启动！
AUTH_USER=admin
AUTH_PASSWORD=请替换为高强度复杂密码
```

保存退出后执行一键上线脚本：

```bash
chmod +x deploy/tencent_deploy.sh
./deploy/tencent_deploy.sh
```

看到输出 `AlphaTrace 已上线！公网访问地址：http://<你的腾讯云公网IP>:8000` 后，即可用浏览器访问并输入 `AUTH_USER` / `AUTH_PASSWORD` 登录使用！

---

## 第五步：上线后 3 分钟验收清单

1. **鉴权检查**：无痕浏览器直接打开 `http://<公网IP>:8000/workspace`，确认会自动跳转到 `/login` 登录页；输入强密码后进入控制台。
2. **真研究链路**：进入「新研究」，提问 *“贵州茅台 600519 最新一期业绩与现金流质量如何？”*（`route=standard` 或 `deep`），确认能在「证据溯源抽屉」看到实时拉取的 A 股财报、巨潮公告与博查搜索新闻。
3. **Qlib 融合实验室**：打开侧边栏「Qlib 量化」，点击「导出 PIT 信号」与「运行 Qlib 消融实验」，确认图表与指标表正常生成。

---

## 日常运维与后续升级 HTTPS

- **查看实时日志**：
  ```bash
  docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml logs -f app
  ```
- **后续绑定备案域名 + 自动免费 HTTPS（443 端口）**：
  1. 在腾讯云解析将域名 A 记录指向服务器公网 IP，并在防火墙放行 `80` 和 `443`；
  2. 一键启动带 Caddy 反代的组合：
     ```bash
     DOMAIN=alphatrace.yourdomain.com \
       docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml --profile https up -d --build
     ```
- **定期备份 MongoDB 数据卷**：
  ```bash
  docker compose exec -T mongo mongodump --db advisor --archive --gzip > backup_$(date +%F).gz
  ```
