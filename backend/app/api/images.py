import os
from uuid import uuid4
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Form
from sqlalchemy.orm import Session
from PIL import Image as PILImage
from app.core.config import settings
from app.core.database import get_db
from app.core.security import require_roles
from app.models.inspection import Image, Product
from app.models.user import User

router = APIRouter(prefix="/images", tags=["images"])


def _save_upload(file: UploadFile) -> tuple[str, int | None, int | None]:
    if file.content_type not in settings.allowed_types:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {file.content_type}")
    os.makedirs(settings.upload_dir, exist_ok=True)
    ext = os.path.splitext(file.filename or "")[1].lower() or ".bin"
    name = f"{uuid4().hex}{ext}"
    path = os.path.join(settings.upload_dir, name)
    content = file.file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(status_code=400, detail="File too large")
    with open(path, "wb") as f:
        f.write(content)
    w = h = None
    try:
        with PILImage.open(path) as img:
            w, h = img.size
    except Exception:
        pass
    return path, w, h


@router.post("/upload")
def upload_image(
    file: UploadFile = File(...),
    product_category: str | None = Form(None),
    product_name: str | None = Form(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "inspector")),
):
    path, w, h = _save_upload(file)
    product_id = None
    if product_category:
        product = Product(name=product_name or product_category, category=product_category)
        db.add(product)
        db.flush()
        product_id = product.id
    img = Image(
        product_id=product_id,
        uploaded_by=current_user.id,
        source_type="upload",
        file_path=path,
        original_filename=file.filename,
        content_type=file.content_type,
        width=w,
        height=h,
        status="valid",
    )
    db.add(img)
    db.commit()
    db.refresh(img)
    return {"id": img.id, "file_path": img.file_path, "width": w, "height": h, "status": img.status}


@router.post("/batch-upload")
def batch_upload(
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("admin", "inspector")),
):
    results = []
    for f in files:
        try:
            path, w, h = _save_upload(f)
            img = Image(uploaded_by=current_user.id, source_type="upload", file_path=path,
                        original_filename=f.filename, content_type=f.content_type, width=w, height=h, status="valid")
            db.add(img)
            db.flush()
            results.append({"filename": f.filename, "id": img.id, "status": "uploaded"})
        except HTTPException as e:
            results.append({"filename": f.filename, "status": "error", "detail": e.detail})
    db.commit()
    return {"items": results, "count": len(results)}


@router.get("")
def list_images(db: Session = Depends(get_db), _: User = Depends(require_roles("admin", "inspector", "viewer"))):
    imgs = db.query(Image).order_by(Image.created_at.desc()).limit(100).all()
    return [{"id": i.id, "file_path": i.file_path, "original_filename": i.original_filename,
             "source_type": i.source_type, "status": i.status, "created_at": i.created_at} for i in imgs]
