"""Generate the fixed 150-prompt benchmark dataset (benchmarks/workload.jsonl)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

WORKLOAD_PATH = Path(__file__).parent / "workload.jsonl"


def build_workload() -> list[dict[str, Any]]:
    """Construct 60 simple, 45 complex, and 45 semantic-paraphrase benchmark prompts."""
    items: list[dict[str, Any]] = []

    # --- 1. 15 Sentiment Classification (Simple) ---
    sentiment_cases = [
        ("The checkout flow was super fast and reliable, I love this platform!", "Positive"),
        ("Customer support never replied and the app keeps crashing on startup.", "Negative"),
        ("The package arrived on Tuesday as scheduled in standard cardboard.", "Neutral"),
        ("Amazing build quality and fantastic battery life on the new release.", "Positive"),
        ("Terrible latency spikes all afternoon, completely broken for production.", "Negative"),
        ("The dashboard uses a blue and gray color palette with standard fonts.", "Neutral"),
        ("I am genuinely impressed by how smooth and intuitive the onboarding felt.", "Positive"),
        ("Awful experience; the billing page failed twice and I want a refund.", "Negative"),
        ("Version 2.4 was deployed to the staging cluster at 14:00 UTC.", "Neutral"),
        ("Best developer tool our engineering team adopted this year!", "Positive"),
        ("Slow queries and buggy exports made the migration utterly useless.", "Negative"),
        ("The conference room has twelve chairs and a whiteboard.", "Neutral"),
        ("Our team is happy with the reliable uptime and clear documentation.", "Positive"),
        ("Very disappointed with the missing webhooks and constant timeouts.", "Negative"),
        ("The monthly invoice PDF contains four line items and a summary total.", "Neutral"),
    ]
    for i, (review, expected) in enumerate(sentiment_cases, start=1):
        items.append(
            {
                "id": f"simple-sentiment-{i:02d}",
                "category": "sentiment",
                "expected_tier": "fast",
                "is_paraphrase": False,
                "paraphrase_of": None,
                "prompt": f"Classify the sentiment of this review as Positive, Negative, or Neutral: {review}",
                "rubric": {"type": "sentiment", "expected": expected},
            }
        )

    # --- 2. 15 Entity Extraction (Simple) ---
    entity_cases = [
        ("Alice Johnson signed a contract with Acme Robotics on 2025-03-14 for $12,500; contact alice@acmerobotics.io.", ["Alice Johnson", "Acme Robotics", "alice@acmerobotics.io", "$12,500"]),
        ("Marcus Chen joined CloudScale Labs on Jan 10, 2025 in Seattle with email marcus@cloudscale.dev.", ["Marcus Chen", "CloudScale Labs", "Seattle", "marcus@cloudscale.dev"]),
        ("Northstar Logistics billed Horizon Energy $48,000 on 2025-06-01 via billing@northstar.com.", ["Northstar Logistics", "Horizon Energy", "$48,000", "billing@northstar.com"]),
        ("Dr. Priya Patel presented VectorDB findings at Summit Health on Mar 22, 2025 (priya@summithealth.org).", ["Priya Patel", "VectorDB", "Summit Health", "priya@summithealth.org"]),
        ("Elena Rostova transferred $9,200 to Beacon Analytics on 2025-04-18 from elena@beacon.ai.", ["Elena Rostova", "Beacon Analytics", "$9,200", "elena@beacon.ai"]),
        ("Apex Semiconductor partnered with Solaris Grid on Feb 05, 2025; inquiries to ops@solarisgrid.io.", ["Apex Semiconductor", "Solaris Grid", "ops@solarisgrid.io"]),
        ("David Kim approved a $75,000 grant for Meridian BioLabs on 2025-07-09 via david@meridianbio.com.", ["David Kim", "Meridian BioLabs", "$75,000", "david@meridianbio.com"]),
        ("Nadia Al-Mansoor launched Crescent FinTech in Austin on Apr 12, 2025 (nadia@crescentft.com).", ["Nadia", "Crescent FinTech", "Austin", "nadia@crescentft.com"]),
        ("Cobalt Security acquired SignalMesh Inc for $150,000 on 2025-08-19; press@cobaltsec.io.", ["Cobalt Security", "SignalMesh Inc", "$150,000", "press@cobaltsec.io"]),
        ("Liam O'Connor renewed Redpine Cloud's license for $6,400 on May 30, 2025 (liam@redpine.cloud).", ["Liam", "Redpine Cloud", "$6,400", "liam@redpine.cloud"]),
        ("Sofia Alvarez audited Vertex Mobility in Denver on 2025-09-11; sofia@vertexmob.com.", ["Sofia Alvarez", "Vertex Mobility", "Denver", "sofia@vertexmob.com"]),
        ("Harbor Freightways paid Pacific Telemetry $22,300 on Jun 15, 2025 via ap@harborfreight.org.", ["Harbor Freightways", "Pacific Telemetry", "$22,300", "ap@harborfreight.org"]),
        ("Kenji Sato shipped Nimbus Storage v3 from Tokyo on 2025-10-02 (kenji@nimbus.jp).", ["Kenji Sato", "Nimbus Storage", "Tokyo", "kenji@nimbus.jp"]),
        ("Rachel Green signed Silverline Media for $18,900 on Jul 21, 2025; rachel@silverlinemedia.tv.", ["Rachel Green", "Silverline Media", "$18,900", "rachel@silverlinemedia.tv"]),
        ("Omar Farooq deployed Atlas Robotics in Boston on 2025-11-03 via omar@atlasbot.io.", ["Omar Farooq", "Atlas Robotics", "Boston", "omar@atlasbot.io"]),
    ]
    for i, (sentence, ents) in enumerate(entity_cases, start=1):
        items.append(
            {
                "id": f"simple-entity-{i:02d}",
                "category": "entity_extraction",
                "expected_tier": "fast",
                "is_paraphrase": False,
                "paraphrase_of": None,
                "prompt": f"Extract the entities, emails, dates, and dollar amounts as JSON from: {sentence}",
                "rubric": {"type": "entities", "expected_entities": ents},
            }
        )

    # --- 3. 15 JSON Formatting (Simple) ---
    json_cases = [
        ("service: gateway, port: 8000, status: healthy", ["service", "port", "status"]),
        ("product: router, price: 49, tier: fast", ["product", "price", "tier"]),
        ("city: Tokyo, country: Japan, population: 14000000", ["city", "country", "population"]),
        ("env: production, region: us-east-1, replicas: 4", ["env", "region", "replicas"]),
        ("model: gpt-4o-mini, provider: openai, active: true", ["model", "provider", "active"]),
        ("ticket: INC-402, priority: high, owner: SRE", ["ticket", "priority", "owner"]),
        ("cache: redis, metric: cosine, threshold: 0.92", ["cache", "metric", "threshold"]),
        ("user: Maya, role: admin, department: platform", ["user", "role", "department"]),
        ("db: sqlite, journal: WAL, sync: normal", ["db", "journal", "sync"]),
        ("job: nightly-backup, schedule: 02:00, retention: 30", ["job", "schedule", "retention"]),
        ("sensor: temp-07, unit: celsius, reading: 23.5", ["sensor", "unit", "reading"]),
        ("invoice: INV-991, currency: USD, amount: 1250", ["invoice", "currency", "amount"]),
        ("cluster: prod-eu, nodes: 12, kubernetes: 1.31", ["cluster", "nodes", "kubernetes"]),
        ("flight: UA-418, origin: SFO, destination: NYC", ["flight", "origin", "destination"]),
        ("book: Designing Data Systems, edition: 1, year: 2017", ["book", "edition", "year"]),
    ]
    for i, (kv_text, keys) in enumerate(json_cases, start=1):
        items.append(
            {
                "id": f"simple-json-{i:02d}",
                "category": "json_format",
                "expected_tier": "fast",
                "is_paraphrase": False,
                "paraphrase_of": None,
                "prompt": f"Convert to JSON object: {kv_text}",
                "rubric": {"type": "json_fields", "required_keys": keys},
            }
        )

    # --- 4. 15 Short Q&A (Simple) ---
    qa_cases = [
        ("What does HTTP 429 mean?", ["429", "rate limit"]),
        ("What does HTTP 503 mean?", ["503", "unavailable"]),
        ("What is cosine similarity?", ["angle", "vector"]),
        ("What is HNSW in vector search?", ["hnsw", "nearest neighbor"]),
        ("What is a circuit breaker in microservices?", ["circuit breaker", "failure"]),
        ("What does idempotency mean in APIs?", ["idempotency", "same"]),
        ("What is OpenTelemetry?", ["opentelemetry", "traces"]),
        ("What is the capital of France?", ["paris"]),
        ("What is the capital of Japan?", ["tokyo"]),
        ("What is the boiling point of water at 1 atm?", ["100"]),
        ("What is the speed of light in a vacuum?", ["299,792,458"]),
        ("What is the difference between TCP vs UDP?", ["tcp", "udp"]),
        ("What is Redis TTL?", ["ttl", "expire"]),
        ("Briefly summarize why HTTP 429 happens in API gateways.", ["429", "rate limit"]),
        ("Briefly explain what Redis TTL controls.", ["ttl", "seconds"]),
    ]
    for i, (q_text, kws) in enumerate(qa_cases, start=1):
        items.append(
            {
                "id": f"simple-qa-{i:02d}",
                "category": "short_qa",
                "expected_tier": "fast",
                "is_paraphrase": False,
                "paraphrase_of": None,
                "prompt": q_text,
                "rubric": {"type": "contains_all", "keywords": kws, "min_length": 4},
            }
        )

    # --- 5. 15 SQL Debugging (Complex) ---
    sql_cases = [
        ("Debug this SQL query where LEFT JOIN omits customers without invoices:\n```sql\nSELECT c.id, COUNT(i.id) FROM customers c LEFT JOIN invoices i ON i.customer_id = c.id WHERE i.paid = true GROUP BY c.id;\n```", ["select", "group by"]),
        ("Why does this SQL query fail with a GROUP BY error on account_name?\n```sql\nSELECT a.id, a.account_name, SUM(t.amount) FROM accounts a LEFT JOIN transactions t ON t.account_id = a.id GROUP BY a.id;\n```", ["select", "group by"]),
        ("Debug why this SQL query returns zero rows when checking deleted_at:\n```sql\nSELECT u.id, u.email FROM subscribers u WHERE u.deleted_at = NULL;\n```", ["select", "is null"]),
        ("Optimize this slow SQL query using `LIKE '%enterprise%'` on a 50M-row events table:\n```sql\nSELECT event_id, payload FROM audit_events WHERE payload LIKE '%enterprise%';\n```", ["select", "index"]),
        ("Debug this SQL reporting query combining LEFT JOIN, NULL checks, and GROUP BY on shipments:\n```sql\nSELECT w.id, w.region, COUNT(s.id) FROM warehouses w LEFT JOIN shipments s ON s.warehouse_id = w.id WHERE s.status = 'delivered' AND w.archived_at = NULL GROUP BY w.id;\n```", ["select", "group by"]),
        ("Fix this SQL query joining employees and departments that drops departments with zero staff:\n```sql\nSELECT d.dept_name, COUNT(e.emp_id) FROM departments d LEFT JOIN employees e ON e.dept_id = d.id WHERE e.active = 1 GROUP BY d.dept_name;\n```", ["select", "group by"]),
        ("Why does `WHERE coupon_code != NULL` silently filter out all rows in this SQL query?\n```sql\nSELECT order_id, total FROM purchases WHERE coupon_code != NULL;\n```", ["select", "is not null"]),
        ("Debug the missing GROUP BY column in this SQL analytics query on mobile sessions:\n```sql\nSELECT p.device_os, p.app_version, AVG(s.duration_sec) FROM platforms p JOIN sessions s ON s.platform_id = p.id GROUP BY p.device_os;\n```", ["select", "group by"]),
        ("Analyze why this SQL search using leading wildcard `LIKE '%timeout%'` triggers a sequential scan:\n```sql\nSELECT log_id, message FROM service_logs WHERE message LIKE '%timeout%';\n```", ["select", "index"]),
        ("Fix this SQL LEFT JOIN on students and enrollments where filtering in WHERE breaks outer join semantics:\n```sql\nSELECT st.id, COUNT(en.course_id) FROM students st LEFT JOIN enrollments en ON en.student_id = st.id WHERE en.term = 'Fall2025' GROUP BY st.id;\n```", ["select", "group by"]),
        ("Debug this SQL query on hospital appointments comparing nullable discharged_at with `= NULL`:\n```sql\nSELECT patient_id, ward FROM admissions WHERE discharged_at = NULL;\n```", ["select", "is null"]),
        ("Why does this SQL aggregation over vendor contracts throw a non-aggregated column error?\n```sql\nSELECT v.vendor_id, v.country, MAX(c.value_usd) FROM vendors v JOIN contracts c ON c.vendor_id = v.vendor_id GROUP BY v.vendor_id;\n```", ["select", "group by"]),
        ("Debug this slow SQL query filtering product SKUs with `LIKE '%pro-max%'` on 20M rows:\n```sql\nSELECT sku, title FROM catalog_items WHERE title LIKE '%pro-max%';\n```", ["select", "index"]),
        ("Fix this SQL query tracking SaaS subscriptions where WHERE clause nullifies LEFT JOIN rows:\n```sql\nSELECT org.id, COUNT(sub.id) FROM organizations org LEFT JOIN subscriptions sub ON sub.org_id = org.id WHERE sub.plan = 'pro' GROUP BY org.id;\n```", ["select", "group by"]),
        ("Debug this SQL query on IoT sensor alerts that fails on `= NULL` and missing GROUP BY:\n```sql\nSELECT s.sensor_id, s.location, COUNT(a.id) FROM sensors s LEFT JOIN alerts a ON a.sensor_id = s.sensor_id WHERE a.acknowledged_at = NULL GROUP BY s.sensor_id;\n```", ["select", "group by"]),
    ]
    for i, (sql_prompt, kws) in enumerate(sql_cases, start=1):
        items.append(
            {
                "id": f"complex-sql-{i:02d}",
                "category": "sql_debug",
                "expected_tier": "frontier",
                "is_paraphrase": False,
                "paraphrase_of": None,
                "prompt": sql_prompt,
                "rubric": {"type": "contains_all", "keywords": kws, "min_length": 40},
            }
        )

    # --- 6. 15 Python Debugging (Complex) ---
    py_cases = [
        ("Debug this Python function where cart items leak across calls:\n```python\ndef add_to_cart(sku, cart=[]):\n    cart.append(sku)\n    return cart\n```", ["mutable", "items=none"]),
        ("Fix the blocking I/O bug inside this Python async weather fetcher:\n```python\nasync def fetch_forecast(city):\n    return requests.get(f'https://weather.internal/{city}').json()\n```", ["blocking", "await"]),
        ("Debug the race condition in this multithreaded Python metrics counter:\n```python\nmetric_hits = 0\ndef record_hit():\n    global metric_hits\n    metric_hits += 1\n```", ["race", "lock"]),
        ("Fix the off-by-one boundary error in this Python pagination slice helper:\n```python\ndef get_page_item(rows, idx):\n    if idx <= len(rows):\n        return rows[idx]\n```", ["len(items)", "def "]),
        ("Debug why `time.sleep(2)` inside `async def poll_queue()` stalls all concurrent FastAPI handlers in Python.", ["blocking", "async"]),
        ("Why does this Python function reuse stale tags across separate blog posts?\n```python\ndef attach_tag(tag, tags=[]):\n    tags.append(tag)\n    return tags\n```", ["mutable", "items=none"]),
        ("Fix the event-loop freeze caused by synchronous HTTP inside this Python async webhook sender:\n```python\nasync def send_webhook(endpoint, data):\n    return requests.post(endpoint, json=data).status_code\n```", ["blocking", "await"]),
        ("Debug the thread-safety race condition in this Python shared inventory decrementer:\n```python\nstock = 100\ndef reserve_unit():\n    global stock\n    stock -= 1\n```", ["race", "lock"]),
        ("Fix the IndexError off-by-one bug in this Python buffer accessor:\n```python\ndef read_slot(buffer, pos):\n    if pos <= len(buffer):\n        return buffer[pos]\n```", ["len(items)", "def "]),
        ("Debug why calling `time.sleep(5)` in `async def health_probe()` blocks every asyncio coroutine.", ["blocking", "async"]),
        ("Debug this Python function where audit entries accumulate unexpectedly between invocations:\n```python\ndef log_audit(event, buffer=[]):\n    buffer.append(event)\n    return buffer\n```", ["mutable", "items=none"]),
        ("Fix the synchronous blocking network call in this Python async billing client:\n```python\nasync def charge_customer(url):\n    return requests.get(url).json()\n```", ["blocking", "await"]),
        ("Debug the unsynchronized shared state race condition in this Python worker pool counter:\n```python\ncompleted_jobs = 0\ndef finish_job():\n    global completed_jobs\n    completed_jobs += 1\n```", ["race", "lock"]),
        ("Fix the off-by-one bounds check in this Python queue peek function:\n```python\ndef peek_index(queue, i):\n    if i <= len(queue):\n        return queue[i]\n```", ["len(items)", "def "]),
        ("Explain why `time.sleep(1)` inside an `async def batch_embed()` coroutine degrades p99 Python throughput.", ["blocking", "async"]),
    ]
    for i, (prompt_body, kws) in enumerate(py_cases, start=1):
        items.append(
            {
                "id": f"complex-python-{i:02d}",
                "category": "python_debug",
                "expected_tier": "frontier",
                "is_paraphrase": False,
                "paraphrase_of": None,
                "prompt": prompt_body,
                "rubric": {"type": "contains_all", "keywords": kws, "min_length": 30},
            }
        )

    # --- 7. 15 Architecture Trade-offs & Multi-Step Logic/Math (Complex) ---
    arch_math_cases = [
        ("Architect a multi-region distributed rate limiter and analyze CAP theorem trade-offs between eventual and strong consistency.", ["cap", "consistency", "latency"]),
        ("Design a high-throughput telemetry pipeline comparing Kafka partitioning vs Redis Streams and analyze durability trade-offs.", ["durability", "latency", "partitioning"]),
        ("Analyze the architectural trade-offs of distributed circuit breakers and sharding for a multi-tenant AI gateway.", ["circuit", "sharding", "trade-off"]),
        ("Architect a semantic caching layer with HNSW vector indexing and discuss consistency vs tail-latency trade-offs.", ["latency", "caching", "consistency"]),
        ("Design a failover strategy across multiple LLM providers and analyze p99 latency vs cost trade-offs.", ["latency", "resilience", "fallback"]),
        ("Calculate step-by-step: If a cloud bill of 1200 USD gets a 25 percent discount, what is the final amount?", ["900"]),
        ("Calculate step-by-step: A gateway processes 40 requests per second for 15 seconds. How many total requests?", ["600"]),
        ("Solve step-by-step: If an API costs 200 USD per day and optimization reduces spend by 40 percent, what is the new daily cost?", ["120"]),
        ("Calculate step-by-step: 2500 tokens per request across 8 requests equals how many total tokens?", ["20000"]),
        ("Solve step-by-step: A cluster has 16 nodes each handling 125 RPS. What is total cluster throughput?", ["2000"]),
        ("Architect a zero-downtime database migration strategy for a distributed ledger under high write throughput.", ["consistency", "durability", "partitioning"]),
        ("Analyze CAP/PACELC trade-offs when choosing Redis vs PostgreSQL for distributed circuit breaker state.", ["consistency", "availability", "latency"]),
        ("Calculate step-by-step: If 500 USD per month drops by 30 percent via semantic caching, what is the new spend?", ["350"]),
        ("Design a backpressure and bounded-queue architecture for asynchronous telemetry logging at scale.", ["queue", "backpressure", "durability"]),
        ("Solve step-by-step: A service handles 60 RPS for 25 seconds. Calculate total requests served.", ["1500"]),
    ]
    for i, (prompt_body, kws) in enumerate(arch_math_cases, start=1):
        items.append(
            {
                "id": f"complex-archmath-{i:02d}",
                "category": "architecture_math",
                "expected_tier": "frontier",
                "is_paraphrase": False,
                "paraphrase_of": None,
                "prompt": prompt_body,
                "rubric": {"type": "contains_all", "keywords": kws, "min_length": 20},
            }
        )

    # --- 8. 45 Semantic Paraphrases (30 Simple + 15 Complex) ---
    # Each paraphrase uses clearly reworded phrasing while preserving identical semantic intent.
    paraphrase_specs: list[tuple[str, str]] = [
        # 15 Sentiment paraphrases
        ("simple-sentiment-01", "Determine the sentiment (Positive, Negative, or Neutral) for this review: The checkout flow was super fast and reliable, I love this platform!"),
        ("simple-sentiment-02", "Evaluate the sentiment of this customer review as Positive, Negative, or Neutral: Customer support never replied and the app keeps crashing on startup."),
        ("simple-sentiment-03", "Rate the sentiment of this feedback as Positive, Negative, or Neutral: The package arrived on Tuesday as scheduled in standard cardboard."),
        ("simple-sentiment-04", "What is the sentiment (Positive, Negative, or Neutral) of this review: Amazing build quality and fantastic battery life on the new release."),
        ("simple-sentiment-05", "Classify the tone of this feedback as Positive, Negative, or Neutral: Terrible latency spikes all afternoon, completely broken for production."),
        ("simple-sentiment-06", "Classify the sentiment of the following review as Positive, Negative, or Neutral: The dashboard uses a blue and gray color palette with standard fonts."),
        ("simple-sentiment-07", "Identify whether this review sentiment is Positive, Negative, or Neutral: I am genuinely impressed by how smooth and intuitive the onboarding felt."),
        ("simple-sentiment-08", "Label the sentiment of this review as Positive, Negative, or Neutral: Awful experience; the billing page failed twice and I want a refund."),
        ("simple-sentiment-09", "Classify the review sentiment (Positive, Negative, or Neutral): Version 2.4 was deployed to the staging cluster at 14:00 UTC."),
        ("simple-sentiment-10", "Determine if the sentiment of this review is Positive, Negative, or Neutral: Best developer tool our engineering team adopted this year!"),
        # 10 Entity & JSON paraphrases
        ("simple-entity-01", "Pull out the entities, email addresses, dates, and dollar amounts in JSON from: Alice Johnson signed a contract with Acme Robotics on 2025-03-14 for $12,500; contact alice@acmerobotics.io."),
        ("simple-entity-02", "Identify and extract entities, emails, dates, and amounts as JSON from: Marcus Chen joined CloudScale Labs on Jan 10, 2025 in Seattle with email marcus@cloudscale.dev."),
        ("simple-entity-03", "Extract company entities, email addresses, dates, and dollar amounts as JSON from: Northstar Logistics billed Horizon Energy $48,000 on 2025-06-01 via billing@northstar.com."),
        ("simple-entity-04", "Return JSON containing the extracted entities, emails, dates, and amounts from: Dr. Priya Patel presented VectorDB findings at Summit Health on Mar 22, 2025 (priya@summithealth.org)."),
        ("simple-entity-05", "Extract all named entities, emails, dates, and dollar amounts into JSON from: Elena Rostova transferred $9,200 to Beacon Analytics on 2025-04-18 from elena@beacon.ai."),
        ("simple-json-01", "Format the following fields as a JSON object: service: gateway, port: 8000, status: healthy"),
        ("simple-json-02", "Return a valid JSON object for these key-value pairs: product: router, price: 49, tier: fast"),
        ("simple-json-03", "Convert these values into a valid JSON object: city: Tokyo, country: Japan, population: 14000000"),
        ("simple-json-04", "Serialize these key-value fields into a JSON object: env: production, region: us-east-1, replicas: 4"),
        ("simple-json-05", "Format into a valid JSON object: model: gpt-4o-mini, provider: openai, active: true"),
        # 10 Short Q&A paraphrases
        ("simple-qa-01", "Explain what the HTTP 429 status code means."),
        ("simple-qa-02", "What is the meaning of HTTP status code 503?"),
        ("simple-qa-03", "Briefly explain what cosine similarity measures."),
        ("simple-qa-04", "What is HNSW used for in vector search?"),
        ("simple-qa-05", "Explain the purpose of a circuit breaker in microservices."),
        ("simple-qa-06", "What does API idempotency mean?"),
        ("simple-qa-07", "What is OpenTelemetry used for?"),
        ("simple-qa-08", "Which city is the capital of France?"),
        ("simple-qa-09", "Which city is the capital of Japan?"),
        ("simple-qa-13", "What does TTL mean in Redis?"),
        # 15 Complex paraphrases (SQL, Python, Architecture/Math)
        ("complex-sql-01", "Troubleshoot this SQL query where LEFT JOIN omits customers without invoices:\n```sql\nSELECT c.id, COUNT(i.id) FROM customers c LEFT JOIN invoices i ON i.customer_id = c.id WHERE i.paid = true GROUP BY c.id;\n```"),
        ("complex-sql-02", "Explain the GROUP BY error on account_name in this SQL statement:\n```sql\nSELECT a.id, a.account_name, SUM(t.amount) FROM accounts a LEFT JOIN transactions t ON t.account_id = a.id GROUP BY a.id;\n```"),
        ("complex-sql-03", "Fix this SQL query returning zero rows when checking deleted_at:\n```sql\nSELECT u.id, u.email FROM subscribers u WHERE u.deleted_at = NULL;\n```"),
        ("complex-sql-04", "Why is this SQL `LIKE '%enterprise%'` query slow on a 50M-row events table and how should we optimize it?\n```sql\nSELECT event_id, payload FROM audit_events WHERE payload LIKE '%enterprise%';\n```"),
        ("complex-sql-05", "Identify and fix the LEFT JOIN, NULL check, and GROUP BY bugs on shipments in this SQL query:\n```sql\nSELECT w.id, w.region, COUNT(s.id) FROM warehouses w LEFT JOIN shipments s ON s.warehouse_id = w.id WHERE s.status = 'delivered' AND w.archived_at = NULL GROUP BY w.id;\n```"),
        ("complex-python-01", "Find and fix the bug where cart items leak across calls in this Python code:\n```python\ndef add_to_cart(sku, cart=[]):\n    cart.append(sku)\n    return cart\n```"),
        ("complex-python-02", "Resolve the blocking I/O issue inside this Python async weather fetcher:\n```python\nasync def fetch_forecast(city):\n    return requests.get(f'https://weather.internal/{city}').json()\n```"),
        ("complex-python-03", "Explain and fix the thread-safety race condition in this Python metrics counter:\n```python\nmetric_hits = 0\ndef record_hit():\n    global metric_hits\n    metric_hits += 1\n```"),
        ("complex-python-04", "Fix the off-by-one boundary bug in this Python pagination slice helper:\n```python\ndef get_page_item(rows, idx):\n    if idx <= len(rows):\n        return rows[idx]\n```"),
        ("complex-python-05", "Why does calling `time.sleep(2)` inside `async def poll_queue()` stall concurrent FastAPI handlers in Python?"),
        ("complex-archmath-01", "Design a multi-region distributed rate limiter and evaluate CAP theorem trade-offs between strong and eventual consistency."),
        ("complex-archmath-02", "Compare Kafka partitioning vs Redis Streams for a high-throughput telemetry pipeline and analyze durability trade-offs."),
        ("complex-archmath-06", "Compute step-by-step: What is the final cost when a 1200 USD cloud bill receives a 25 percent discount?"),
        ("complex-archmath-07", "Work out step-by-step: How many total requests does a gateway handle at 40 requests per second over 15 seconds?"),
        ("complex-archmath-08", "Solve step-by-step: What is the new daily cost if a 200 USD/day API reduces spend by 40 percent?"),
    ]

    by_id = {item["id"]: item for item in items}
    for idx, (orig_id, para_prompt) in enumerate(paraphrase_specs, start=1):
        orig = by_id[orig_id]
        items.append(
            {
                "id": f"paraphrase-{idx:02d}",
                "category": f"{orig['category']}_paraphrase",
                "expected_tier": orig["expected_tier"],
                "is_paraphrase": True,
                "paraphrase_of": orig_id,
                "prompt": para_prompt,
                "rubric": orig["rubric"],
            }
        )

    assert len(items) == 150, f"Expected 150 prompts, got {len(items)}"
    return items


def write_workload(path: Path = WORKLOAD_PATH) -> Path:
    items = build_workload()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item) + "\n")
    return path


if __name__ == "__main__":
    out = write_workload()
    print(f"Wrote 150 benchmark prompts to {out}")
