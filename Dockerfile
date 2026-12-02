# Build stage: compile the C++ extension into a wheel.
FROM python:3.11-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY pyproject.toml setup.py ./
COPY src ./src
COPY minivectordb ./minivectordb
RUN pip wheel --no-cache-dir --wheel-dir /wheels .

# Runtime stage: no compiler, just the wheel and the server deps.
FROM python:3.11-slim
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir "$(ls /wheels/minivectordb-*.whl)[server]" && rm -rf /wheels
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
ENV MVDB_DATA=/data MVDB_FSYNC=always
VOLUME /data
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "minivectordb.server:app", "--host", "0.0.0.0", "--port", "8000"]
