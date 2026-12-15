# МLOps · ДЗ 3 · Эксплуатация LLM-агента поддержки NimbusDesk

Сервис поддержки NimbusDesk на базе **FastAPI**, **PostgreSQL + pgvector**, **vLLM (`Qwen/Qwen2.5-3B-Instruct`)** и **Arize Phoenix (OpenTelemetry)** с потоковой выдачей (SSE), долговременной памятью, проверкой прав доступа и двухэтапным подтверждением создания обращений.

## Структура репозитория
- `app/agent_api/` — основной сервис агента (RAG, память, инструменты, цикл агента, SSE API, OpenTelemetry).
- `app/domain_api/` — внешний HTTP-сервис предметной области поверх `data/service_state.json` с поддержкой `idempotency_key` и имитации сбоев.
- `configs/` — версионируемые конфигурации `baseline.yaml` и `candidate.yaml`.
- `data/` — исходные данные (`knowledge.jsonl`, `service_state.json`, `cases_dev.jsonl`, `cases_eval.jsonl`) и 12 собственных сценариев (`cases_custom.jsonl`).
- `tests/` — автоматические проверки (`make test`) без платных вызовов LLM.
- `scripts/` — скрипты оценки качества (`run_eval.py`) и нагрузочного тестирования (`run_load.py`).
- `artifacts/` — сохранённые результаты оценки (`eval/`), нагрузки (`load/`) и трасс (`traces/`).
- `reports/REPORT.md` — полный отчёт по результатам экспериментов и решению о выпуске.

## Запуск из чистого клона

1. Создайте `.env` из шаблона:
   ```bash
   cp .env.example .env
   ```
2. Запустите все сервисы (требуется NVIDIA GPU с ~10 ГБ свободной VRAM для vLLM):
   ```bash
   make up
   ```
3. Проверьте готовность приложения, PostgreSQL, Domain API и LLM:
   ```bash
   make health
   ```
4. Загрузите базу знаний в векторное хранилище (повторный запуск идемпотентен):
   ```bash
   make seed
   ```
5. Запустите автотесты, оценку качества и нагрузочные замеры:
   ```bash
   make test
   make eval CONFIG=baseline
   make eval CONFIG=candidate
   make load CONFIG=candidate CONCURRENCY=4
   ```
6. Остановка и очистка:
   - `make down` — остановить контейнеры с сохранением томов БД и кэша моделей;
   - `make clean` — полностью удалить контейнеры, тома PostgreSQL/Domain API и временные артефакты только этого проекта.
