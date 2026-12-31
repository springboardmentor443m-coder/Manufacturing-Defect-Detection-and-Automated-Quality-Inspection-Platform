from pydantic_settings import BaseSettings, SettingsConfigDict
class Settings(BaseSettings):
    app_name:str='VisionInspect AI'; database_url:str='sqlite:///./visioninspect.db'; secret_key:str='CHANGE_ME'
    access_token_expire_minutes:int=480; frontend_origins:str='http://localhost:5173'; upload_dir:str='storage/uploads'
    artifact_dir:str='storage/artifacts'; max_upload_mb:int=10; patchcore_root:str='trained_models/patchcore'
    unet_root:str='trained_models/unet'; classifier_root:str='trained_models/classifier'
    classifier_confidence_threshold:float=0.6
    default_model:str='patchcore'; warmup_models:bool=True
    model_config=SettingsConfigDict(env_file='.env',extra='ignore')
settings=Settings()
