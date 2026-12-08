FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git ripgrep libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir numpy==2.3.5 pandas==2.3.3 scipy==1.16.3 \
    scikit-learn==1.7.2 lightgbm==4.6.0 pytest==8.4.2 statsmodels==0.14.5
RUN groupadd --gid 10001 researcher && useradd --uid 10001 --gid 10001 --create-home researcher \
    && git config --system --add safe.directory /workspace \
    && git config --system user.name 'Research Worker' \
    && git config --system user.email 'research-worker@example.invalid'
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HOME=/tmp
USER 10001:10001
WORKDIR /workspace
