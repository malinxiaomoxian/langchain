import os
import uuid
from pathlib import Path

import oss2
from dotenv import load_dotenv
from fastapi import HTTPException, UploadFile

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

ALLOWED_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
MAX_SIZE = 10 * 1024 * 1024

_bucket: oss2.Bucket | None = None


def get_bucket() -> oss2.Bucket:
    global _bucket
    if _bucket is None:
        auth = oss2.Auth(
            os.getenv("OSS_ACCESS_KEY_ID"),
            os.getenv("OSS_ACCESS_KEY_SECRET"),
        )
        _bucket = oss2.Bucket(auth, os.getenv("OSS_ENDPOINT"), os.getenv("OSS_BUCKET"))
    return _bucket


def build_image_url(object_key: str) -> str:
    base_url = os.getenv("OSS_PUBLIC_BASE_URL", "").strip()
    if base_url:
        return f"{base_url.rstrip('/')}/{object_key}"
    expire = int(os.getenv("OSS_URL_EXPIRE_SECONDS", "3600"))
    params = {"response-content-disposition": "inline"}
    return get_bucket().sign_url("GET", object_key, expire, params=params)


async def upload_image(file: UploadFile) -> dict:
    ext = ALLOWED_TYPES.get(file.content_type or "")
    if ext is None:
        raise HTTPException(status_code=400, detail="仅支持 jpg/png/webp/gif 格式图片")

    data = await file.read()
    if len(data) > MAX_SIZE:
        raise HTTPException(status_code=400, detail="图片大小不能超过 10MB")

    object_key = f"images/{uuid.uuid4().hex}{ext}"
    try:
        get_bucket().put_object(
            object_key,
            data,
            headers={
                "Content-Type": file.content_type,
                "Content-Disposition": "inline",
            },
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"上传 OSS 失败: {type(e).__name__}: {e}")
    # ... existing code ...

    return {"object_key": object_key, "url": build_image_url(object_key)}