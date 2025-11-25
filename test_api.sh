#!/bin/bash
# VGGT API 전체 테스트 스크립트

echo "=================================="
echo "VGGT API 전체 테스트"
echo "=================================="

API_URL="http://localhost:8000"

# 색상 코드
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 1. Health Check
echo -e "\n${YELLOW}1. Health Check 테스트${NC}"
response=$(curl -s ${API_URL}/health)
echo "응답: $response"

if echo "$response" | grep -q '"status":"healthy"'; then
    echo -e "${GREEN}✓ Health Check 성공${NC}"
else
    echo -e "${RED}✗ Health Check 실패${NC}"
    exit 1
fi

# 2. GLB 형식 테스트
echo -e "\n${YELLOW}2. GLB 형식 reconstruction 테스트${NC}"
rm -f test_output.glb
curl -X POST ${API_URL}/reconstruct \
  -F "video=@examples/videos/room.mp4" \
  -F "conf_thres=3.0" \
  -F "show_cam=true" \
  -F "fps=1.0" \
  -F "output_format=glb" \
  --output test_output.glb \
  -s -w "\nHTTP Status: %{http_code}\n"

if [ -f test_output.glb ]; then
    size=$(ls -lh test_output.glb | awk '{print $5}')
    file_type=$(file test_output.glb | cut -d: -f2)
    echo "파일 크기: $size"
    echo "파일 타입: $file_type"
    
    if echo "$file_type" | grep -q "glTF"; then
        echo -e "${GREEN}✓ GLB 파일 생성 성공${NC}"
    else
        echo -e "${RED}✗ GLB 파일 형식 오류${NC}"
    fi
else
    echo -e "${RED}✗ GLB 파일 생성 실패${NC}"
fi

# 3. PLY 형식 테스트
echo -e "\n${YELLOW}3. PLY 형식 reconstruction 테스트${NC}"
rm -f test_output.ply
curl -X POST ${API_URL}/reconstruct \
  -F "video=@examples/videos/room.mp4" \
  -F "conf_thres=3.0" \
  -F "show_cam=false" \
  -F "fps=1.0" \
  -F "output_format=ply" \
  --output test_output.ply \
  -s -w "\nHTTP Status: %{http_code}\n"

if [ -f test_output.ply ]; then
    size=$(ls -lh test_output.ply | awk '{print $5}')
    echo "파일 크기: $size"
    
    # PLY 파일 헤더 확인
    first_line=$(head -n 1 test_output.ply)
    echo "첫 줄: $first_line"
    
    if [ "$first_line" = "ply" ]; then
        echo -e "${GREEN}✓ PLY 파일 생성 성공 (ASCII 형식)${NC}"
        
        # 색상 정보 확인
        echo -e "\n${YELLOW}PLY 파일 헤더:${NC}"
        head -n 15 test_output.ply
        
        # 첫 몇 개 포인트 확인
        echo -e "\n${YELLOW}첫 3개 포인트:${NC}"
        sed -n '/end_header/,+3p' test_output.ply | tail -3
        
    else
        echo -e "${RED}✗ PLY 파일 형식 오류 (glTF 바이너리일 수 있음)${NC}"
        echo "서버가 재시작되지 않았거나 코드가 반영되지 않았습니다."
    fi
else
    echo -e "${RED}✗ PLY 파일 생성 실패${NC}"
fi

# 4. 이미지로 reconstruction 테스트
echo -e "\n${YELLOW}4. 이미지로 PLY reconstruction 테스트${NC}"
rm -f test_images.ply

# 예제 이미지 찾기
if [ -d "examples/room/images" ]; then
    images=$(ls examples/room/images/*.{png,jpg,jpeg} 2>/dev/null | head -5)
    if [ -n "$images" ]; then
        curl_cmd="curl -X POST ${API_URL}/reconstruct"
        for img in $images; do
            curl_cmd="$curl_cmd -F images=@$img"
        done
        curl_cmd="$curl_cmd -F conf_thres=3.0 -F output_format=ply --output test_images.ply -s -w \"\nHTTP Status: %{http_code}\n\""
        
        eval $curl_cmd
        
        if [ -f test_images.ply ]; then
            first_line=$(head -n 1 test_images.ply)
            if [ "$first_line" = "ply" ]; then
                echo -e "${GREEN}✓ 이미지로 PLY 생성 성공${NC}"
            else
                echo -e "${RED}✗ PLY 형식 오류${NC}"
            fi
        else
            echo -e "${RED}✗ 파일 생성 실패${NC}"
        fi
    else
        echo -e "${YELLOW}⚠ 테스트용 이미지 없음, 스킵${NC}"
    fi
else
    echo -e "${YELLOW}⚠ examples/room/images 디렉토리 없음, 스킵${NC}"
fi

# 5. 정리
echo -e "\n${YELLOW}5. 생성된 테스트 파일${NC}"
ls -lh test_output.* test_images.* 2>/dev/null

echo -e "\n=================================="
echo "테스트 완료!"
echo "=================================="
