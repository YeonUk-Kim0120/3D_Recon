#!/bin/bash
# VGGT API 테스트 파일 정리 스크립트

echo "🧹 VGGT API 테스트 파일 정리"
echo "================================"

# 현재 디렉토리의 테스트 파일들
echo -e "\n📁 테스트 결과 파일 삭제 중..."
rm -vf test_reconstruction.ply
rm -vf test_new.ply
rm -vf test_output.glb
rm -vf test_output.ply
rm -vf test_images.ply
rm -vf reconstruction_video.glb
rm -vf reconstruction_video.ply
rm -vf reconstruction_images.ply

# api_outputs 디렉토리 전체 삭제
echo -e "\n📂 API 임시 세션 디렉토리 삭제 중..."
if [ -d "api_outputs" ]; then
    du -sh api_outputs/
    rm -rf api_outputs/
    echo "✓ api_outputs/ 디렉토리 삭제 완료"
else
    echo "api_outputs/ 디렉토리가 없습니다."
fi

echo -e "\n✅ 정리 완료!"
echo "남은 디스크 공간:"
df -h . | tail -1 | awk '{print "  사용: "$3" / 전체: "$2" ("$5" 사용 중)"}'
