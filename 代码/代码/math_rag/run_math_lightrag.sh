#!/bin/bash

# 数学领域 LightRAG 启动脚本

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo "========================================"
echo "数学领域 LightRAG 启动脚本"
echo "========================================"

# 检查 .env 文件
if [ -f .env ]; then
    echo -e "${GREEN}✓ 发现 .env 配置文件，正在加载...${NC}"
    export $(cat .env | grep -v '^#' | xargs)
else
    echo -e "${YELLOW}⚠ 未发现 .env 文件，将使用环境变量或默认配置${NC}"
fi

# 检查 OPENAI_API_KEY
if [ -z "$OPENAI_API_KEY" ]; then
    echo -e "${RED}✗ 错误：OPENAI_API_KEY 环境变量未设置${NC}"
    echo ""
    echo "请设置环境变量："
    echo "  export OPENAI_API_KEY='your-api-key'"
    echo "  export OPENAI_API_BASE='https://api.openai.com/v1'"
    echo ""
    echo "或创建 .env 文件："
    echo "  cp .env.example .env"
    echo "  # 编辑 .env 文件填入您的配置"
    exit 1
fi

echo -e "${GREEN}✓ API 配置检查通过${NC}"
echo "  - API Base: ${OPENAI_API_BASE:-https://api.openai.com/v1}"
echo "  - LLM Model: ${LLM_MODEL:-gpt-4o-mini}"
echo "  - Embedding Model: ${EMBEDDING_MODEL:-text-embedding-3-large}"
echo ""

# 运行脚本
echo "启动 LightRAG..."
python run_math_lightrag.py

# 检查退出状态
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ 执行成功${NC}"
else
    echo -e "${RED}✗ 执行失败${NC}"
    exit 1
fi
