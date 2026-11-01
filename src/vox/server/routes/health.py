from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from vox.operations import system as system_operations
from vox.server.app_services import app_scheduler

router = APIRouter()


@router.get("/v1/health")
@router.get("/health")
@router.get("/healthz")
async def health():
    result = system_operations.get_health_status(
        request=system_operations.health_status_request_from_fields(),
    )
    return system_operations.health_status_payload(result)


@router.get("/readyz")
async def readiness(request: Request):
    result = system_operations.get_readiness_status(
        scheduler=app_scheduler(request),
        request=system_operations.readiness_status_request_from_fields(),
    )
    payload = system_operations.readiness_status_payload(result)
    if result.unhealthy_models:
        return JSONResponse(status_code=503, content=payload)
    return payload


@router.get("/v1/models/loaded")
async def list_running(request: Request):
    scheduler = app_scheduler(request)
    result = system_operations.list_loaded_models(
        scheduler=scheduler,
        request=system_operations.list_loaded_models_request_from_fields(),
    )
    return system_operations.list_loaded_models_payload(result)
