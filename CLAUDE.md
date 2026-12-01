# Silm — база проекта

> Для Claude: сначала «Сейчас» и всё до «Закладок», журнал — по задаче. После каждой правки, попытки фикса и проверки добавь строку в «Журнал» и разнеси важное по разделам. Метки: !! критично, ! важно.

## Сейчас · обновлено 2026-12-01
- Этап: v0.2.0 готова (EXE через GitHub Actions). Ждём, когда Андрий создаст репозиторий LGF5411/silm → пуш main + метка v0.2.0 → сборка с самопроверкой на Windows → первый запуск exe у него
- Что: своя Windows-программа Андрия с двумя локальными ИИ — «Дизайнер» (критика скриншотов + вёрстка, Ollama) и «Картинки» (SDXL на stable-diffusion.cpp); без облачных API; следующий этап — дообучение на его примерах
- Стек и где лежит: Python 3.12 (Flask на 127.0.0.1 + pywebview/WebView2), интерфейс — один `static/index.html`; PyInstaller onefile → `Silm.exe`; данные — `%LOCALAPPDATA%\Silm`; репо LGF5411/silm (ещё не создан), архив silm-v0.2.0.zip
- Готово: окно WebView2; переключатель моделей; скачивание моделей Ollama, движка (≈ 1 ГБ) и SDXL (≈ 7,3 ГБ) из программы с прогрессом, остановкой и докачкой; картинки по шагам с отменой, перевод русских описаний Дизайнером; «Проверить и исправить» — снимок всей страницы через Edge (CDP); «В обучение» → `dataset/designer.jsonl`; правила Дизайнера редактируются в настройках; самопроверка exe
- Следующий шаг: пуш и сборка → Андрий запускает Silm.exe, скачивает движок + SDXL, пробует оба ИИ → правка ошибок первого запуска → копим 300–500 примеров «В обучение» → QLoRA
- Известные баги: снимок «Телефон 390» у страницы шире экрана (нет переноса) — Chrome уменьшает масштаб, снимок выходит высоким и пустым справа; старые чаты v0.1 (папка `data` рядом с app.py) не переносятся
- Последняя проверка: 2026-12-01 — на имитациях Ollama/sd-cli/зеркала (tests/ui_flow.py, 16/16 ✓): 1400×900 ✓ чат, размышления, предпросмотр, критика по настоящему снимку Chrome, «В обучение», картинки 3:2, «Ещё вариант», настройки (движок, SDXL с остановкой и докачкой Range, pull gemma4:12b); 1920×1080 ✓ предпросмотр ПК и телефон; ошибок консоли нет. PyInstaller-сборка на Linux + `--selftest` ✓. Не проверено: exe на Windows (проверит CI), окно WebView2, настоящая Ollama и качество ответов, настоящий sd-cli на RTX 4070

## Решения и правила (утверждено — без согласия не менять)
- !! Никаких облачных API: модели только локальные. Дизайнер — Ollama (Silm сама запускает `ollama serve` и останавливает свою при выходе), Картинки — sd-cli
- !! Видеокарта одна (12 ГБ): `gpu_lock` в server.py; перед картинкой `ollama.unload_all()`; sd-cli — отдельный процесс на каждую картинку, VRAM освобождается при его выходе. Перевод описания — `keep_alive: 0`
- !! Версия движка закреплена: `ENGINE_TAG = master-1158-b3319c0` (images.py). Ключи sd-cli проверены по исходникам этой версии; при смене версии — сверить ключи и имена файлов (`sd-master-<sha7>-bin-win-cuda12-x64.zip`, `cudart-sd-bin-win-cu12-x64.zip`)
- !! API сервера — только 127.0.0.1 и с токеном `X-Silm-Token` (токен в адресе окна `?t=`); `/files/` без токена (картинки в <img>)
- ! Данные — в `%LOCALAPPDATA%\Silm` (SILM_HOME переопределяет): chats, files, engine/sd, models/image, dataset, prompts, tmp, silm.log, settings.json. Ресурсы exe (static, prompts) — `paths.resource()`
- ! Снимок для критики — Edge/Chrome без окна через CDP: экран 1440×900 (телефон 390×844), страница прокручивается до конца (появления при прокрутке), снимок целиком до 3200 px; запасной путь — `--screenshot` первого экрана
- ! Предпросмотр показывает настоящий экран 1440×900 / 390×844, вписанный в панель (100vh как у живого человека)
- ! Сборка: только по Run workflow или метке v* (экономия минут Actions); метка = номер в `silm/__init__.py`; выпуск — `gh release create` без сторонних actions
- ! Модель Дизайнера — со зрением; по умолчанию qwen3.5:9b, вторая — gemma4:12b (7,6 ГБ, официальный тег Ollama)
- ! Картинки — SDXL base + VAE fp16-fix (sd-cli `-m … --vae …`), dpm++2m/karras, 28 шагов, cfg 6; свои .safetensors из `models\image` — без VAE
- ! Дизайн интерфейса: спокойный светлый, без «таблеток» и лишних рамок, сдержанные шрифты, значения с иконками (видит/не видит картинки, размышляет, размер)
- ! Создание дизайна = HTML-код + рендер + снимок + критика той же моделью (цикл), не рисование пикселями
- Название Silm рабочее (предложил Claude); иконка — `tools/make_icon.py`

## Не повторять (пробовали — не сработало)
- ! Снимок через `--screenshot` с окном во всю высоту страницы → блоки на 100vh раздуваются на весь снимок → только CDP с экраном 900 px
- Перезагрузка iframe через removeAttribute('srcdoc') + srcdoc → двойная навигация (ломала Playwright) → метка-комментарий в конце srcdoc
- Иконка толстой ломаной `d.line(..., joint="curve")` → зазубрины и стык → контур глаза двумя залитыми фигурами
- torch + diffusers в exe → несколько ГБ; заменено движком stable-diffusion.cpp (скачивается из программы)

## Пройдено (решённые проблемы)
- ! sd-cli пишет прогресс через `\r` без перевода строки → читаем `stdout.read1` и режем по `\r|\n`; загрузка весов — MB/s/GB/s, шаги — it/s (2026-12-01)
- ! У окна без консоли sys.stdout = None → print/логи роняли бы программу → logs.setup() пишет в silm.log (2026-12-01)
- ! Кириллица и пробелы в путях Windows → sd-cli читает аргументы через CommandLineToArgvW (проверено по исходникам); описание передаём файлом `--prompt-file` (2026-12-01)
- Картинка грузилась после отрисовки → лента не докручивалась → width/height у <img> и докрутка по load (2026-12-01)
- Шапка предпросмотра переносилась на 1400 → «Сохранить» и «Закрыть» — иконки (2026-12-01)

## Этапы
- 2026-12-01 замысел: свой ИИ-специалист по дизайну, обучение без API; путь «готовая открытая модель + дообучение»
- 2026-12-01 v0.1 — оболочка на Python (Flask + pywebview), запуск через .bat
- 2026-12-01 v0.2.0 — EXE через GitHub Actions, скачивание всего из программы, sd-cli вместо diffusers, CDP-снимки, «В обучение» ◀ сейчас

## Закладки (что где лежит)
- запуск, окно, закрытие → `silm/main.py` (open_window, cleanup, режим --browser с ping)
- сервер и API → `silm/server.py`: chat (поток think/text), api_image (перевод → выгрузка Ollama → sd-cli в потоке), api_render, task_start, dataset_add, save_as, build_messages
- Ollama → `silm/ollama.py`: ensure_running, models (capabilities из /api/show), pull, unload_all, RECOMMENDED
- движок и модели картинок → `silm/images.py`: ENGINE_TAG/ENGINE_FILES, install_engine, list_devices, CATALOG, download_model, generate (разбор прогресса), kill_current
- снимок страницы → `silm/render.py`: browsers, screenshot → _cdp_shot / _cli_shot, SCROLL_JS
- фоновые задачи и докачка → `silm/tasks.py`: start, download (Range, .part), remote_size
- настройки и правила → `silm/settings.py` (DEFAULTS, prompt/set_prompt); исходные правила → `prompts/designer.txt`, `critique.txt` ({width}), `image.txt`
- пути → `silm/paths.py`; журнал → `silm/logs.py`; самопроверка exe → `silm/selftest.py`
- интерфейс → `static/index.html`: renderSettingsDyn, noticeHtml, sendChat, sendImage, critique, openTrain, fitPreview, taskHtml
- сборка → `silm.spec`, `.github/workflows/build.yml`, иконка `tools/make_icon.py` → `assets/`
- проверки → `tests/`: fake_ollama.py, fake_sd_cli.py, mirror.py (Range + редирект), dev_server.py, ui_flow.py. Запуск: см. «Как проверять»

## Как проверять (без видеокарты)
```
mkdir -p /tmp/mirror && (собрать sd-engine.zip с tests/fake_sd_cli.py как sd-cli, cudart.zip, sdxl.bin 60 МБ, vae.bin)
python tests/fake_ollama.py 18434 & MIRROR_RATE=15000000 python tests/mirror.py /tmp/mirror 18080 &
python tests/dev_server.py 18765 18434 18080 &
SILM_HOME=/tmp/silm-dev python tests/ui_flow.py /tmp/shots   # нужен чистый SILM_HOME
SILM_HOME=/tmp/x python run.py --selftest                      # то же, что делает CI
```

## Журнал (новое сверху)
- 2026-12-01 ! решение: репо LGF5411/silm ещё не создан — попросил Андрия создать (Public: бесплатные минуты Actions); подготовлен локальный git с первым коммитом и архив
- 2026-12-01 тест ✓ PyInstaller-сборка на Linux (24,5 МБ) + `--selftest`: ресурсы, токен, CDP-снимок 1440×1043
- 2026-12-01 тест ✓ ключи sd-cli сверены по исходникам b3319c0 (prompt-file, sampling-method, scheduler, list-devices…)
- 2026-12-01 тест ✓ ui_flow 16/16 (см. «Последняя проверка»)
- 2026-12-01 фикс ✓ предпросмотр: настоящий экран 1440×900/390×844 вписан в панель; шапка не переносится; картинки докручивают ленту
- 2026-12-01 фикс ✗ removeAttribute('srcdoc') для перезагрузки → двойная навигация → заменено меткой в конце srcdoc
- 2026-12-01 изм v0.2.0: пакет silm/ (main, server, ollama, images, render, tasks, settings, paths, logs, selftest), новый index.html (настройки, прогресс, размышления, «В обучение»), silm.spec, build.yml, иконка
- 2026-12-01 ! решение (Claude): картинки — stable-diffusion.cpp (CUDA, скачивается ≈ 1 ГБ) вместо torch/diffusers — exe остаётся ~25 МБ, VRAM освобождается сам
- 2026-12-01 ! отзыв: «сделай программу с этими двумя ИИ, потом обучим; EXE, пушить на гит как у Lobby»
- 2026-12-01 отзыв: Qwen3.5 в Ollama работает; ComfyUI просил скачать FLUX dev 31,8 ГБ — не нужно
- 2026-12-01 тест ✓ v0.1 на имитации Ollama в Chrome 1920
- 2026-12-01 ! решение (Claude предложил, Андрий сказал «делаем»): Python + окно Windows, Ollama как скрытый двигатель, ComfyUI не нужен

## Архив
