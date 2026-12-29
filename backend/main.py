import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from sqlalchemy import inspect as inspect_database
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, defer
import jwt

from app.auth import create_access_token, get_password_hash, verify_password
from app.config import (
    ACCESS_TOKEN_EXPIRE_SECONDS,
    ALGORITHM,
    CORS_ORIGINS,
    SECRET_KEY,
    UPLOAD_DIR,
)
from app.database import Base, SessionLocal, engine, get_db
from app.models import Inspection, User
from app.schemas import InspectionResult, TokenResponse, UserCreate
from app.services.model_service import ModelService, UnknownProductError


MODEL_DIR = Path(__file__).resolve().parent / "models"
MAX_IMAGE_SIZE = 20 * 1024 * 1024
INSPECTION_MIGRATIONS = {
    "product": "VARCHAR(100)",
    "type_review_required": "BOOLEAN",
    "classification_score": "FLOAT",
    "score": "FLOAT",
    "threshold": "FLOAT",
    "defect_area_pct": "FLOAT",
    "type_confidence": "FLOAT",
    "severity_score": "FLOAT",
    "action": "VARCHAR(50)",
    "model_status": "VARCHAR(50)",
    "regions_json": "TEXT",
    "analysis_json": "TEXT",
}


def migrate_inspection_columns():
    columns = {
        column["name"]
        for column in inspect_database(engine).get_columns("inspections")
    }
    with engine.begin() as connection:
        for name, sql_type in INSPECTION_MIGRATIONS.items():
            if name not in columns:
                connection.exec_driver_sql(
                    f"ALTER TABLE inspections ADD COLUMN {name} {sql_type}"
                )


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    migrate_inspection_columns()
    app.state.model_service = ModelService.load(MODEL_DIR)
    yield
    app.state.model_service = None


app = FastAPI(title="VisionInspect AI", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["Authorization", "Content-Type"],
)

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/login")


def get_current_user(
    token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)
):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email = payload.get("sub")
        if not isinstance(email, str) or not email:
            raise HTTPException(status_code=401, detail="Invalid token")
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from exc

    user = db.query(User).filter(User.email == email).first()
    if user is None or not user.is_active:
        raise HTTPException(status_code=401, detail="User is inactive or no longer exists")
    return user


def get_model_service(request: Request) -> ModelService:
    service = getattr(request.app.state, "model_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Inspection models are not ready")
    return service


def inspection_to_response(inspection: Inspection, include_analysis: bool = False):
    response = {
        column.name: getattr(inspection, column.name)
        for column in Inspection.__table__.columns
        if column.name not in {"regions_json", "analysis_json", "file_path"}
    }
    response["regions"] = json.loads(inspection.regions_json or "[]")
    response["analysis"] = (
        json.loads(inspection.analysis_json)
        if include_analysis and inspection.analysis_json
        else None
    )
    return response


def read_upload(file: UploadFile):
    data = file.file.read(MAX_IMAGE_SIZE + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty")
    if len(data) > MAX_IMAGE_SIZE:
        raise HTTPException(status_code=413, detail="Image larger than 20 MB")
    return data


@app.get("/")
def home():
    return {"message": "VisionInspect AI backend is running", "status": "ok"}


@app.post("/register", response_model=TokenResponse)
def register(user: UserCreate, db: Session = Depends(get_db)):
    email = str(user.email).lower()
    existing = db.query(User).filter(User.email == email).first()
    if existing:
        raise HTTPException(status_code=409, detail="An account with this email already exists")

    user_data = User(
        full_name=user.full_name,
        email=email,
        password_hash=get_password_hash(user.password),
        role="qa_engineer",
    )
    db.add(user_data)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=409, detail="An account with this email already exists"
        ) from exc
    db.refresh(user_data)

    access_token = create_access_token({"sub": user_data.email})
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_EXPIRE_SECONDS,
        "user": {
            "id": user_data.id,
            "full_name": user_data.full_name,
            "email": user_data.email,
            "role": user_data.role,
        },
    }


@app.post("/login", response_model=TokenResponse)
def login(
    form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)
):
    db_user = db.query(User).filter(User.email == form.username.strip().lower()).first()
    if (
        db_user is None
        or not db_user.is_active
        or not verify_password(form.password, db_user.password_hash)
    ):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    access_token = create_access_token({"sub": db_user.email})
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_EXPIRE_SECONDS,
        "user": {
            "id": db_user.id,
            "full_name": db_user.full_name,
            "email": db_user.email,
            "role": db_user.role,
        },
    }


@app.get("/products")
def products(
    current_user: User = Depends(get_current_user),
    model_service: ModelService = Depends(get_model_service),
):
    return model_service.list_products()


@app.post("/classify")
def classify_image(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    model_service: ModelService = Depends(get_model_service),
):
    data = read_upload(file)
    try:
        rgb = model_service.decode_image(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return model_service.classify(rgb)


@app.post("/upload-image")
def upload_image(
    file: UploadFile = File(...),
    product: Optional[str] = Form(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    model_service: ModelService = Depends(get_model_service),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected")
    if product and product not in model_service.inspectors:
        raise HTTPException(status_code=422, detail="Unsupported product selection")

    data = read_upload(file)
    try:
        model_service.decode_image(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    original_name = Path(file.filename.replace("\\", "/")).name
    suffix = Path(original_name).suffix.lower()
    if len(suffix) > 10:
        suffix = ""
    stored_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    stored_path.write_bytes(data)

    inspection = Inspection(
        user_id=current_user.id,
        file_name=original_name[:255],
        file_path=str(stored_path),
        product=product,
        status="uploaded",
    )
    db.add(inspection)
    db.commit()
    db.refresh(inspection)

    return {
        "message": "Image uploaded successfully",
        "inspection_id": inspection.id,
        "file_name": inspection.file_name,
    }


@app.post("/predict/{inspection_id}")
def predict_inspection(
    inspection_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    model_service: ModelService = Depends(get_model_service),
):
    inspection = (
        db.query(Inspection)
        .filter(
            Inspection.id == inspection_id,
            Inspection.user_id == current_user.id,
        )
        .options(defer(Inspection.analysis_json))
        .first()
    )
    if inspection is None:
        raise HTTPException(status_code=404, detail="Inspection not found")

    try:
        result = model_service.inspect(
            Path(inspection.file_path).read_bytes(),
            selected_product=inspection.product,
        )
    except UnknownProductError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    is_defective = result["is_defective"]
    inspection.status = (
        "defective" if is_defective else "needs_review" if result["needs_review"] else "normal"
    )
    inspection.product = result["product"]
    inspection.defect_type = result.get("defect_type")
    inspection.confidence = result.get("type_confidence")
    inspection.type_review_required = result.get("type_review_required", False)
    inspection.severity = result.get("level")
    inspection.classification_score = result["classification_score"]
    inspection.score = result["score"]
    inspection.threshold = result["threshold"]
    inspection.defect_area_pct = result["defect_area_pct"]
    inspection.type_confidence = result.get("type_confidence")
    inspection.severity_score = result.get("severity")
    inspection.action = result.get("action", "PASS")
    inspection.model_status = result.get("model_status")
    inspection.regions_json = json.dumps(result.get("regions", []))
    inspection.analysis_json = json.dumps(result)
    review_reasons = []
    if result.get("review_reason"):
        review_reasons.append(result["review_reason"])
    if result.get("type_review_required"):
        review_reasons.append("The predicted defect type is below the confidence threshold.")
    inspection.notes = " ".join(review_reasons) or None
    db.commit()

    return {
        **result,
        "inspection_id": inspection.id,
        "status": inspection.status,
        "severity_level": result.get("level"),
    }


@app.get("/inspections", response_model=List[InspectionResult])
def get_inspections(
    current_user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    inspections = (
        db.query(Inspection)
        .filter(Inspection.user_id == current_user.id)
        .options(defer(Inspection.analysis_json))
        .order_by(Inspection.id.desc())
        .all()
    )
    return [inspection_to_response(inspection) for inspection in inspections]


@app.get("/inspections/{inspection_id}", response_model=InspectionResult)
def get_inspection(
    inspection_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    inspection = (
        db.query(Inspection)
        .filter(
            Inspection.id == inspection_id,
            Inspection.user_id == current_user.id,
        )
        .first()
    )
    if inspection is None:
        raise HTTPException(status_code=404, detail="Inspection not found")
    return inspection_to_response(inspection, include_analysis=True)


@app.get("/dashboard")
def dashboard(
    current_user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    inspections = (
        db.query(Inspection)
        .filter(Inspection.user_id == current_user.id)
        .options(defer(Inspection.analysis_json))
        .all()
    )
    defective = sum(item.status == "defective" for item in inspections)
    normal = sum(item.status == "normal" for item in inspections)
    reviewed = defective + normal
    return {
        "total_inspections": len(inspections),
        "defective_count": defective,
        "normal_count": normal,
        "needs_review_count": sum(item.status == "needs_review" for item in inspections),
        "defect_rate_pct": round(defective / reviewed * 100, 2) if reviewed else 0,
        "user": current_user.email,
        "full_name": current_user.full_name,
    }
