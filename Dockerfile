FROM node:22-alpine AS ui
WORKDIR /src
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build
FROM python:3.12-slim
WORKDIR /app/backend
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/app ./app
COPY --from=ui /src/dist /app/frontend/dist
RUN useradd --system --uid 10001 visioninspect && mkdir -p /data && chown visioninspect:visioninspect /data
USER visioninspect
ENV VISION_DATA=/data
EXPOSE 8000
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]
