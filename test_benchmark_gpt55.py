

import os
import json
import base64
import time
import signal
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from openai import OpenAI, APIError, RateLimitError, APITimeoutError
import random

# ============== Configuration ==============
# API Configuration
DEFAULT_API_KEY = os.getenv("API_KEY", "")
DEFAULT_BASE_URL = os.getenv("BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = "gpt-5.5"

# Benchmark Configuration
BENCHMARK_PATH = Path("/mnt/data/tengyuewang/data/newpipeline/results/test/benchmark.json")

# CoT Configuration
ENABLE_COT = False  # Currently set to False, Chain of Thought is disabled

# Retry Configuration
MAX_RETRIES = 10
INITIAL_RETRY_DELAY = 2  # seconds
MAX_RETRY_DELAY = 120  # seconds
EXPONENTIAL_BASE = 2

# Connection timeout configuration
TIMEOUT_SECONDS = 120

# Prompt template (consistent with the original test_benchmark.py)
PROMPT_TEMPLATE = """You are a mechanical engineering expert. Answer the following question based on the provided images and your knowledge.

Question: {question}

Provide a clear and concise short answer in less than 10 words."""


def load_benchmark(benchmark_path: Path) -> Dict[str, Any]:
    with open(benchmark_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def build_message(sample: Dict[str, Any], benchmark_dir: Path) -> Dict[str, Any]:
    question = sample.get("question", "")
    image_paths = sample.get("image_paths", [])

    content = []

    # Add text prompt
    content.append({
        "type": "text",
        "text": PROMPT_TEMPLATE.format(question=question)
    })

    # Add images
    if image_paths:
        for img_path in image_paths:
            full_path = benchmark_dir / img_path if not Path(img_path).is_absolute() else Path(img_path)
            if full_path.exists():
                with open(full_path, "rb") as img_file:
                    img_base64 = base64.b64encode(img_file.read()).decode("utf-8")
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_base64}"
                        }
                    })
            else:
                print(f"Warning: Image not found: {full_path}")

    return {"role": "user", "content": content}


def call_api_with_retry(
    client: OpenAI,
    messages: List[Dict[str, Any]],
    model: str = MODEL_NAME,
    api_key: str | None = None,
    base_url: str | None = None,
) -> Tuple[Optional[str], Optional[str]]:

    last_error = None
    retry_delay = INITIAL_RETRY_DELAY

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=4096,
                timeout=TIMEOUT_SECONDS,
                tools=[]  # Disable tools (such as web search)
            )
            
            content = response.choices[0].message.content
            return content, None

        except (RateLimitError, APIError) as e:
            last_error = str(e)
            error_str = str(e).lower()
            
            # Check whether it is a model congestion error
            is_congestion = any(keyword in error_str for keyword in [
                "rate limit", "too many requests", "quota", "capacity",
                "overloaded", "congestion", "busy", "temporarily unavailable"
            ])

            if attempt < MAX_RETRIES - 1:
                if is_congestion:
                    # Model congestion, use exponential backoff
                    sleep_time = retry_delay * (0.5 + random.random())
                    print(f"    Model congestion, retrying in {sleep_time:.1f}s (attempt {attempt + 1}/{MAX_RETRIES})...")
                else:
                    # Other API errors
                    sleep_time = retry_delay * (0.5 + random.random())
                    print(f"    API error: {last_error[:80]}...")
                    print(f"    Retrying in {sleep_time:.1f}s (attempt {attempt + 1}/{MAX_RETRIES})...")

                time.sleep(sleep_time)
                retry_delay = min(retry_delay * EXPONENTIAL_BASE, MAX_RETRY_DELAY)

                # Try to recreate the client (reconnect on disconnect)
                try:
                    client.close()
                except:
                    pass
                client = OpenAI(api_key=api_key, base_url=base_url)
            else:
                print(f"    Reached maximum retries ({MAX_RETRIES})")

        except APITimeoutError as e:
            last_error = f"Timeout: {str(e)}"
            if attempt < MAX_RETRIES - 1:
                sleep_time = retry_delay * (0.5 + random.random())
                print(f"    Timeout, retrying in {sleep_time:.1f}s (attempt {attempt + 1}/{MAX_RETRIES})...")
                time.sleep(sleep_time)
                retry_delay = min(retry_delay * EXPONENTIAL_BASE, MAX_RETRY_DELAY)
            else:
                print(f"    Reached maximum retries ({MAX_RETRIES})")

        except Exception as e:
            last_error = f"{type(e).__name__}: {str(e)}"
            if attempt < MAX_RETRIES - 1:
                sleep_time = retry_delay * (0.5 + random.random())
                print(f"    Error: {last_error[:80]}...")
                print(f"    Retrying in {sleep_time:.1f}s (attempt {attempt + 1}/{MAX_RETRIES})...")
                time.sleep(sleep_time)
                retry_delay = min(retry_delay * EXPONENTIAL_BASE, MAX_RETRY_DELAY)
            else:
                print(f"    Reached maximum retries ({MAX_RETRIES})")

    return None, last_error


def load_existing_results(output_path: Path) -> List[Dict[str, Any]]:
    """Load existing results for checkpoint resumption"""
    if output_path.exists():
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
                elif isinstance(data, dict) and "results" in data:
                    return data["results"]
        except Exception as e:
            print(f"Warning: Failed to load existing results: {e}")
    return []


def save_results(results: List[Dict[str, Any]], output_path: Path):
    """Save results to file"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def run_sample(
    client: OpenAI,
    sample: Dict[str, Any],
    benchmark_dir: Path,
    idx: int,
    model: str,
    api_key: str | None,
    base_url: str | None,
) -> Dict[str, Any]:
    """Run a single sample"""
    try:
        # Build message
        messages = [build_message(sample, benchmark_dir)]

        # Call API
        start_time = time.time()
        response_content, error = call_api_with_retry(
            client,
            messages,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        elapsed_time = time.time() - start_time
        
        result = {
            "index": idx,
            "image_paths": sample.get("image_paths", []),
            "question": sample.get("question", ""),
            "ground_truth": sample.get("short_answer", ""),
            "model_response": response_content if response_content else "",
            "final_answer": "",
            "latency_seconds": elapsed_time,
            "success": response_content is not None,
            "error": error
        }
        return result
        
    except Exception as e:
        return {
            "index": idx,
            "image_paths": sample.get("image_paths", []),
            "question": sample.get("question", ""),
            "ground_truth": sample.get("short_answer", ""),
            "model_response": "",
            "final_answer": "",
            "latency_seconds": 0,
            "success": False,
            "error": f"{type(e).__name__}: {str(e)}"
        }


def run_benchmark(
    client: OpenAI,
    benchmark: Dict[str, Any],
    benchmark_dir: Path,
    start_index: int = 0,
    end_index: Optional[int] = None,
    output_path: Optional[Path] = None,
    worker_id: int = 0,
    model: str = MODEL_NAME,
    api_key: str | None = None,
    base_url: str | None = None,
) -> List[Dict[str, Any]]:
    samples = benchmark.get("samples", [])
    
    if end_index is None:
        end_index = len(samples)
    
    # Load existing results to support checkpoint resumption
    existing_results = load_existing_results(output_path) if output_path else []
    completed_indices = {r.get("index") for r in existing_results}
    results = existing_results.copy()

    pending_count = sum(
        1 for s in samples[start_index:end_index]
        if s.get("index", 0) not in completed_indices
    )
    total = end_index - start_index

    worker_prefix = f"[Worker-{worker_id}]" if worker_id > 0 else ""
    print(f"\n{worker_prefix} Running benchmark: {total} samples (index {start_index} to {end_index-1})")
    print(f"{worker_prefix} Completed: {len(existing_results)}, Pending: {pending_count}")
    print("=" * 60)

    for i, sample in enumerate(samples[start_index:end_index], start=start_index):
        idx = sample.get("index", i + 1)

        # Skip completed samples
        if idx in completed_indices:
            print(f"{worker_prefix} [{i+1}/{len(samples)}] Sample {idx}... skipped (completed)")
            continue

        print(f"{worker_prefix} [{i+1}/{len(samples)}] Sample {idx}...", end=" ", flush=True)

        # Run sample
        result = run_sample(client, sample, benchmark_dir, idx, model, api_key, base_url)
        results.append(result)

        # Print result
        if result["success"]:
            print(f"Success ({result['latency_seconds']:.1f}s)")
            # Print response preview
            response_preview = result['model_response'][:100].replace('\n', ' ') if result['model_response'] else ""
            if response_preview:
                print(f"{worker_prefix}   Answer: {response_preview}...")
        else:
            print(f"Failed ({result['latency_seconds']:.1f}s)")
            print(f"{worker_prefix}   Error: {result['error'][:80] if result['error'] else 'Unknown'}")

        # Save results immediately
        if output_path:
            save_results(results, output_path)
    
    return results


def worker_process(args: Tuple) -> List[Dict[str, Any]]:
    """Multiprocessing worker function"""
    api_key, base_url, model, benchmark_path, start_index, end_index, output_path, worker_id = args

    # Create client
    client = OpenAI(api_key=api_key, base_url=base_url)

    # Load benchmark
    benchmark = load_benchmark(benchmark_path)
    benchmark_dir = benchmark_path.parent

    # Run benchmark
    results = run_benchmark(
        client=client,
        benchmark=benchmark,
        benchmark_dir=benchmark_dir,
        start_index=start_index,
        end_index=end_index,
        output_path=output_path,
        worker_id=worker_id,
        model=model,
        api_key=api_key,
        base_url=base_url,
    )
    
    try:
        client.close()
    except:
        pass
    
    return results


def print_summary(results: List[Dict[str, Any]]):
    """Print statistics summary"""
    total = len(results)
    successful = sum(1 for r in results if r.get("success"))
    failed = total - successful
    total_time = sum(r.get("latency_seconds", 0) for r in results)
    
    print("\n" + "=" * 60)
    print("Benchmark Test Results Summary")
    print("=" * 60)
    print(f"Total samples: {total}")
    print(f"Success: {successful} ({successful/total*100:.1f}%)" if total > 0 else "Success: 0")
    print(f"Failed: {failed} ({failed/total*100:.1f}%)" if total > 0 else "Failed: 0")
    print(f"Total time: {total_time:.1f}s")
    if total > 0:
        print(f"Average time: {total_time/total:.1f}s/sample")


def main():
    global MAX_RETRIES, TIMEOUT_SECONDS, ENABLE_COT
    
    import argparse
    
    parser = argparse.ArgumentParser(description="GPT-5.5 Benchmark Test Script (01tree.ai)")
    parser.add_argument("--api_key", type=str, default=None, help="API key (default: API_KEY environment variable)")
    parser.add_argument("--base_url", type=str, default=None, help="API base URL (default: BASE_URL environment variable)")
    parser.add_argument("--model", type=str, default=MODEL_NAME, help="Model name")
    parser.add_argument("--benchmark", type=str, default=str(BENCHMARK_PATH), help="Benchmark JSON path")
    parser.add_argument("--start", type=int, default=0, help="Start index")
    parser.add_argument("--end", type=int, default=None, help="End index")
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers (default: 1)")
    parser.add_argument("--retries", type=int, default=MAX_RETRIES, help="Maximum retries")
    parser.add_argument("--timeout", type=int, default=TIMEOUT_SECONDS, help="Timeout in seconds")
    parser.add_argument("--cot", action="store_true", help="Enable Chain of Thought mode")
    parser.add_argument("--no-cot", dest="cot", action="store_false", help="Disable Chain of Thought mode")
    parser.set_defaults(cot=ENABLE_COT)
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("API_KEY") or DEFAULT_API_KEY
    base_url = args.base_url or os.getenv("BASE_URL") or DEFAULT_BASE_URL
    if not api_key:
        raise SystemExit("Missing API key. Set API_KEY or pass --api_key.")
    
    MAX_RETRIES = args.retries
    TIMEOUT_SECONDS = args.timeout
    ENABLE_COT = args.cot
    
    # Print CoT configuration info
    print("=" * 60)
    print("GPT-5.5 Benchmark Test Configuration")
    print("=" * 60)
    print(f"API: {base_url}")
    print(f"Model: {args.model}")
    print(f"CoT mode: {'Enabled' if ENABLE_COT else 'Disabled'}")
    print("=" * 60)

    # Load benchmark
    benchmark_path = Path(args.benchmark)
    print(f"Loading benchmark: {benchmark_path}...")
    benchmark = load_benchmark(benchmark_path)
    print(f"Benchmark: {benchmark.get('benchmark_name', 'unknown')}")
    print(f"Total samples: {benchmark.get('total_samples', 0)}")
    
    benchmark_dir = benchmark_path.parent
    
    # Output path
    if args.output:
        output_path = Path(args.output)
    else:
        # Default output to close_source directory
        output_path = benchmark_dir.parent.parent / "close_source" / "eval_results_gpt55.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Determine processing range
    total_samples = len(benchmark.get("samples", []))
    start_index = args.start
    end_index = args.end if args.end is not None else total_samples

    if args.workers == 1:
        # Single-process mode
        client = OpenAI(api_key=api_key, base_url=base_url)

        # Test connection
        print("Testing API connection...")
        try:
            client.models.list()
            print("API connection successful!")
        except Exception as e:
            print(f"API connection failed: {e}")
            return
        
        results = run_benchmark(
            client=client,
            benchmark=benchmark,
            benchmark_dir=benchmark_dir,
            start_index=start_index,
            end_index=end_index,
            output_path=output_path,
            model=args.model,
            api_key=api_key,
            base_url=base_url,
        )
        
        try:
            client.close()
        except:
            pass
    else:
        # Multi-process mode
        num_workers = args.workers
        samples_per_worker = (end_index - start_index) // num_workers
        remainder = (end_index - start_index) % num_workers

        print(f"\nLaunching {num_workers} parallel workers...")
        print(f"Total samples: {end_index - start_index}")
        print(f"Each worker handles approximately: ~{samples_per_worker} samples")

        # Prepare worker arguments
        worker_args = []
        current_start = start_index
        for worker_id in range(num_workers):
            worker_end = current_start + samples_per_worker
            if worker_id < remainder:
                worker_end += 1

            worker_args.append((
                api_key,
                base_url,
                args.model,
                benchmark_path,
                current_start,
                worker_end,
                output_path,
                worker_id + 1
            ))
            current_start = worker_end

        # Use multiprocessing pool
        with mp.Pool(num_workers) as pool:
            worker_results = pool.map(worker_process, worker_args)

        # Merge results
        results = []
        for wr in worker_results:
            results.extend(wr)

        # Sort by index
        results.sort(key=lambda x: x.get("index", 0))

        # Save final results
        save_results(results, output_path)

    # Print summary
    print_summary(results)

    # Save final results
    save_results(results, output_path)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
