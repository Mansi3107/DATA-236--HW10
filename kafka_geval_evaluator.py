import argparse
import json
import time
import uuid
from typing import Any, Dict, List, Optional

from kafka import KafkaConsumer, KafkaProducer
from deepeval.metrics import GEval
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase, LLMTestCaseParams


# =========================
# Configuration
# =========================
KAFKA_BOOTSTRAP_SERVERS = "localhost:9092"
INBOX_TOPIC = "inbox"
TASKS_TOPIC = "tasks"
DRAFTS_TOPIC = "drafts"
FINAL_TOPIC = "final"

OLLAMA_MODEL_NAME = "llama3.2"
OLLAMA_BASE_URL = "http://localhost:11434"


# =========================
# Local judge model (Ollama)
# =========================
judge_model = OllamaModel(
    model=OLLAMA_MODEL_NAME,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)


# =========================
# Demo traces
# =========================
DEMO_TRACES: List[Dict[str, Any]] = [
    {
        "correlation_id": "demo-001",
        "question": "Explain the concept of Big O notation in simple terms.",
        "plan": [
            "Define Big O notation in plain language.",
            "Explain that it describes how running time or memory grows as input size increases.",
            "Give a simple real-world analogy.",
            "Provide common examples like O(1), O(n), and O(n^2).",
            "Keep the explanation beginner-friendly and concise.",
        ],
        "draft": (
            "Big O notation is a way to describe how efficient an algorithm is as the input gets bigger. "
            "It tells you how fast the work grows. For example, O(1) means the work stays the same, "
            "O(n) means it grows in a straight line, and O(n^2) means it grows much faster."
        ),
        "final": (
            "Big O notation is a simple way to describe how the time or memory used by a program grows when "
            "the amount of data gets bigger. Think of it as a growth label. If something is O(1), the work stays "
            "about the same no matter how much data you have. If it is O(n), the work grows in a straight line as "
            "the data grows. If it is O(n^2), the work grows much faster because every item may need to be compared "
            "with many others. Big O helps us compare algorithms and choose ones that will still work well when the "
            "input becomes large."
        ),
    },
    {
        "correlation_id": "demo-002",
        "question": "What is the difference between SQL and NoSQL databases?",
        "plan": [
            "Define SQL databases.",
            "Define NoSQL databases.",
            "Compare data structure, schema, scalability, and common use cases.",
            "Mention that one is not always better than the other.",
            "Keep the answer easy to understand.",
        ],
        "draft": (
            "SQL databases store data in tables and usually use a fixed schema. "
            "NoSQL databases can store data in more flexible formats like documents or key-value pairs. "
            "SQL is often used when relationships and consistency are important, while NoSQL is often used "
            "for large-scale or flexible applications."
        ),
        "final": (
            "SQL and NoSQL databases differ mainly in how they store and organize data. SQL databases use tables "
            "with rows and columns and usually require a fixed schema, which makes them strong for structured data, "
            "relationships, and transactions. NoSQL databases are more flexible and can store data as documents, "
            "key-value pairs, wide columns, or graphs, which can make them useful for rapidly changing data or very "
            "large-scale systems. SQL is often a good choice when accuracy, joins, and strict structure matter. "
            "NoSQL is often a good choice when flexibility, speed, and horizontal scaling matter more."
        ),
    },
]


# =========================
# Metric builders
# =========================
def build_plan_quality_metric() -> GEval:
    return GEval(
        name="Plan Quality",
        model=judge_model,
        criteria=(
            "Evaluate whether the planner's plan is clear, relevant to the user's question, logically ordered, "
            "complete enough to guide a writer, and actionable."
        ),
        evaluation_steps=[
            "Check whether the plan directly addresses the user's question.",
            "Check whether the steps are clear, specific, and actionable.",
            "Check whether the plan is logically ordered.",
            "Check whether the plan covers the important parts needed for a good answer.",
            "Penalize vague, irrelevant, redundant, or missing steps.",
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        threshold=0.5,
        verbose_mode=False,
    )


def build_helpfulness_metric(metric_name: str) -> GEval:
    return GEval(
        name=metric_name,
        model=judge_model,
        criteria=(
            "Evaluate whether the answer is helpful, accurate, easy to understand, complete enough for the user's "
            "question, and concise without omitting important information."
        ),
        evaluation_steps=[
            "Check whether the answer addresses the user's question directly.",
            "Check whether the answer is easy to understand and well written.",
            "Check whether the answer includes the important details needed by the user.",
            "Check whether the answer avoids unnecessary fluff while still being complete.",
            "Penalize unclear, incorrect, incomplete, or unhelpful answers.",
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        threshold=0.5,
        verbose_mode=False,
    )


def build_improvement_metric() -> GEval:
    return GEval(
        name="Final-vs-Draft Improvement",
        model=judge_model,
        criteria=(
            "Evaluate whether the final answer is a meaningful improvement over the draft in clarity, completeness, "
            "organization, and helpfulness, without becoming inaccurate or unnecessarily verbose."
        ),
        evaluation_steps=[
            "Use the expected output as the earlier draft and the actual output as the final answer.",
            "Check whether the final answer is clearer than the draft.",
            "Check whether the final answer is more complete or better organized than the draft.",
            "Check whether the final answer remains accurate and relevant.",
            "Give a low score if the final answer changes very little or becomes worse.",
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=0.5,
        verbose_mode=False,
    )


# =========================
# Evaluation helpers
# =========================
def evaluate_metric(metric: GEval, test_case: LLMTestCase) -> Dict[str, Any]:
    metric.measure(test_case)
    return {
        "name": metric.name,
        "score": round(float(metric.score), 3) if metric.score is not None else None,
        "reason": metric.reason if hasattr(metric, "reason") else "",
        "passed": bool(metric.is_successful()) if hasattr(metric, "is_successful") else None,
    }


def evaluate_trace(trace: Dict[str, Any]) -> Dict[str, Any]:
    question = trace["question"]
    plan_text = (
        "\n".join(f"{idx + 1}. {step}" for idx, step in enumerate(trace["plan"]))
        if isinstance(trace["plan"], list)
        else str(trace["plan"])
    )
    draft_text = trace["draft"]
    final_text = trace["final"]

    print("=" * 70)
    print(f"Evaluating trace: {trace['correlation_id']}")
    print(f"Question : {question}")
    print("=" * 70)

    print("\n[Stage 1] Planner - Plan Quality")
    plan_case = LLMTestCase(
        input=question,
        actual_output=plan_text,
    )
    plan_result = evaluate_metric(build_plan_quality_metric(), plan_case)
    print_metric_result(plan_result)

    print("\n[Stage 2] Writer - Helpfulness")
    writer_case = LLMTestCase(
        input=question,
        actual_output=draft_text,
    )
    writer_result = evaluate_metric(
        build_helpfulness_metric("Writer Helpfulness"),
        writer_case,
    )
    print_metric_result(writer_result)

    print("\n[Stage 3] Reviewer - Helpfulness")
    reviewer_case = LLMTestCase(
        input=question,
        actual_output=final_text,
    )
    reviewer_result = evaluate_metric(
        build_helpfulness_metric("Reviewer Helpfulness"),
        reviewer_case,
    )
    print_metric_result(reviewer_result)

    print("\n[Stage 4] Reviewer - Final-vs-Draft Improvement")
    improvement_case = LLMTestCase(
        input=question,
        actual_output=final_text,
        expected_output=draft_text,
    )
    improvement_result = evaluate_metric(build_improvement_metric(), improvement_case)
    print_metric_result(improvement_result)

    return {
        "correlation_id": trace["correlation_id"],
        "question": question,
        "plan_quality": plan_result,
        "writer_helpfulness": writer_result,
        "reviewer_helpfulness": reviewer_result,
        "improvement": improvement_result,
    }


def print_metric_result(result: Dict[str, Any]) -> None:
    print(f"Score : {result['score']}")
    if result.get("reason"):
        print(f"Reason: {result['reason']}")


def print_summary(results: List[Dict[str, Any]]) -> None:
    if not results:
        print("\nNo results to summarize.")
        return

    def avg(key: str) -> float:
        values = [r[key]["score"] for r in results if r[key]["score"] is not None]
        return round(sum(values) / len(values), 3) if values else 0.0

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Average Plan Quality              : {avg('plan_quality')}")
    print(f"Average Writer Helpfulness        : {avg('writer_helpfulness')}")
    print(f"Average Reviewer Helpfulness      : {avg('reviewer_helpfulness')}")
    print(f"Average Final-vs-Draft Improvement: {avg('improvement')}")
    print("=" * 70)


# =========================
# Kafka helpers
# =========================
def create_producer() -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )


def create_consumer(topics: List[str]) -> KafkaConsumer:
    return KafkaConsumer(
        *topics,
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        auto_offset_reset="latest",
        enable_auto_commit=True,
        group_id=f"geval-evaluator-{uuid.uuid4()}",
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        consumer_timeout_ms=1000,
    )


def send_question(question: str, correlation_id: str) -> None:
    producer = create_producer()
    message = {
        "correlation_id": correlation_id,
        "question": question,
        "timestamp": time.time(),
    }
    producer.send(INBOX_TOPIC, value=message)
    producer.flush()
    producer.close()


def collect_trace_from_kafka(correlation_id: str, timeout_seconds: int = 60) -> Optional[Dict[str, Any]]:
    consumer = create_consumer([TASKS_TOPIC, DRAFTS_TOPIC, FINAL_TOPIC])

    trace: Dict[str, Any] = {
        "correlation_id": correlation_id,
        "question": None,
        "plan": None,
        "draft": None,
        "final": None,
    }

    deadline = time.time() + timeout_seconds

    try:
        while time.time() < deadline:
            records = consumer.poll(timeout_ms=1000)
            for _, messages in records.items():
                for msg in messages:
                    payload = msg.value
                    if payload.get("correlation_id") != correlation_id:
                        continue

                    if msg.topic == TASKS_TOPIC:
                        trace["plan"] = payload.get("plan") or payload.get("tasks") or payload.get("content")
                        trace["question"] = payload.get("question", trace["question"])
                    elif msg.topic == DRAFTS_TOPIC:
                        trace["draft"] = payload.get("draft") or payload.get("content")
                        trace["question"] = payload.get("question", trace["question"])
                    elif msg.topic == FINAL_TOPIC:
                        trace["final"] = payload.get("final") or payload.get("content")
                        trace["question"] = payload.get("question", trace["question"])

            if trace["plan"] is not None and trace["draft"] is not None and trace["final"] is not None:
                return trace

            time.sleep(0.5)
    finally:
        consumer.close()

    return None


# =========================
# Run modes
# =========================
def run_demo_evaluation() -> None:
    print("=" * 70)
    print("DEMO MODE - using mock Kafka agent traces")
    print("=" * 70)

    all_results: List[Dict[str, Any]] = []
    for trace in DEMO_TRACES:
        result = evaluate_trace(trace)
        all_results.append(result)

    print_summary(all_results)


def run_live_evaluation(question: str) -> None:
    correlation_id = str(uuid.uuid4())

    print("=" * 70)
    print("LIVE MODE - Kafka agent evaluation")
    print("=" * 70)
    print(f"Correlation ID: {correlation_id}")
    print(f"Question      : {question}")
    print("\nSending question to inbox topic...")

    send_question(question, correlation_id)
    print("Waiting for planner, writer, and reviewer outputs...")

    trace = collect_trace_from_kafka(correlation_id, timeout_seconds=60)
    if trace is None:
        print("\nTimed out waiting for all agent outputs.")
        print("Make sure your Kafka broker is running and your Planner/Writer/Reviewer agents are active.")
        return

    trace["question"] = question
    result = evaluate_trace(trace)
    print_summary([result])


# =========================
# Main
# =========================
def main() -> None:
    parser = argparse.ArgumentParser(description="Kafka agent evaluator using DeepEval + Ollama")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo mode using built-in mock traces (no Kafka required).",
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Run live mode by sending a question through Kafka and evaluating the resulting trace.",
    )
    args = parser.parse_args()

    try:
        if args.demo:
            run_demo_evaluation()
        elif args.question:
            run_live_evaluation(args.question)
        else:
            print("Usage:")
            print("  python kafka_geval_evaluator.py --demo")
            print('  python kafka_geval_evaluator.py --question "Your question here"')
    except Exception as e:
        print("\nERROR:")
        print(str(e))
        print("\nTroubleshooting:")
        print("1. Make sure Ollama is running.")
        print(f"2. Make sure the model '{OLLAMA_MODEL_NAME}' exists in Ollama.")
        print("3. Try: ollama list")
        print(f"4. Try: ollama run {OLLAMA_MODEL_NAME}")
        print("5. If using live mode, make sure Kafka is running on localhost:9092.")


if __name__ == "__main__":
    main()