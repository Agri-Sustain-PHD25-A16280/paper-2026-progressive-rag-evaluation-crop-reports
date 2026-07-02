import logging
import os
import time
from typing import Any, Optional
import requests
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# ---------------------------- Configuration ----------------------------
logger = logging.getLogger(__name__)
load_dotenv()
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
DATA_DIR = os.path.join(BASE_DIR, "1_data")
DEFAULT_OPENAI_API_VERSION = "2024-08-01-preview"
DEFAULT_CLAUDE_API_VERSION = "2024-05-01-preview"
DEFAULT_SYSTEM_PROMPT = (
	"You are an agronomist specialized in the Australian grain industry. Help grain growers with practical, clear, and useful information. Answer the question based on your expertise and knowledge of the Australian grain industry. "
)
DEFAULT_BENCHMARK_INPUT_FILE = "Test_Set_New.xlsx"
DEFAULT_BENCHMARK_OUTPUT_FILE = "Test_Set_New_GeneralLLM_Answered.xlsx"
DEFAULT_BENCHMARK_EVAL_OUTPUT_FILE = "Test_Set_New_GeneralLLM_Answered_processed.xlsx"

# Rate limiting configuration
DEFAULT_RATE_LIMIT_DELAY = 0.5  # seconds between requests (adjust based on your API tier)
DEFAULT_MAX_RETRIES = 3  # number of retry attempts
DEFAULT_INITIAL_BACKOFF = 1.0  # initial backoff in seconds
DEFAULT_BACKOFF_MULTIPLIER = 2.0  # exponential backoff multiplier
DEFAULT_MAX_BACKOFF = 60.0  # max backoff in seconds
DEFAULT_EVAL_TIMEOUT = 120.0  # timeout (seconds) for evaluation model calls

AZURE_EVALUATION_DEPLOYMENT = os.getenv("AZURE_EVALUATION_DEPLOYMENT")
AZURE_CHAT_DEPLOYMENT = os.getenv("AZURE_CHAT_DEPLOYMENT")

_eval_llm: Optional[AzureChatOpenAI] = None
_eval_deployment_name: Optional[str] = None
_eval_timeout_seconds: Optional[float] = None
_last_api_call_time: float = 0.0  # Track last API call time for rate limiting

def _get_env_value(*names: str) -> Optional[str]:
	for name in names:
		value = os.getenv(name)
		if value and value.strip():
			return value.strip()
	return None


def _resolve_data_path(path: str) -> str:
	"""Resolve a relative benchmark path against the repository data directory."""
	if os.path.isabs(path):
		return path
	return os.path.join(DATA_DIR, path)

# ---------------------------- Rate Limiting & Retry Logic ----------------------------

def _apply_rate_limit(delay_seconds: float = DEFAULT_RATE_LIMIT_DELAY) -> None:
	"""Apply rate limiting delay between API calls."""
	global _last_api_call_time
	elapsed = time.time() - _last_api_call_time
	if elapsed < delay_seconds:
		sleep_time = delay_seconds - elapsed
		logger.debug(f"Rate limiting: sleeping for {sleep_time:.2f}s")
		time.sleep(sleep_time)
	_last_api_call_time = time.time()

def _is_rate_limit_error(response_status: int) -> bool:
	"""Check if error response indicates rate limiting."""
	return response_status == 429

def _should_retry(exception: Exception, attempt: int, max_retries: int) -> bool:
	"""Determine if we should retry based on exception type and attempt count."""
	if attempt >= max_retries:
		return False
	
	error_str = str(exception).lower()
	# Retry on rate limits, timeouts, and connection errors
	retry_conditions = [
		"429",  # Rate limit
		"timeout",
		"connection",
		"temporarily",
		"overloaded",
		"throttled",
	]
	return any(condition in error_str for condition in retry_conditions)

def _call_with_retry(
	func,
	*args,
	max_retries: int = DEFAULT_MAX_RETRIES,
	initial_backoff: float = DEFAULT_INITIAL_BACKOFF,
	backoff_multiplier: float = DEFAULT_BACKOFF_MULTIPLIER,
	max_backoff: float = DEFAULT_MAX_BACKOFF,
	delay_seconds: float = DEFAULT_RATE_LIMIT_DELAY,
	**kwargs
) -> Any:
	"""
	Call a function with exponential backoff retry logic.
	
	Args:
		func: Function to call
		max_retries: Number of retry attempts
		initial_backoff: Initial backoff time in seconds
		backoff_multiplier: Multiplier for exponential backoff
		max_backoff: Maximum backoff time in seconds
	"""
	backoff = initial_backoff
	last_exception = None
	
	for attempt in range(max_retries + 1):
		try:
			_apply_rate_limit(delay_seconds=delay_seconds)
			return func(*args, **kwargs)
		except Exception as exc:
			last_exception = exc
			if not _should_retry(exc, attempt, max_retries):
				raise
			
			# Calculate exponential backoff
			current_backoff = min(backoff, max_backoff)
			logger.warning(
				f"API call failed (attempt {attempt + 1}/{max_retries + 1}): {exc}. "
				f"Retrying in {current_backoff:.1f}s..."
			)
			time.sleep(current_backoff)
			backoff *= backoff_multiplier
	
	raise last_exception


def _require_question(question: str) -> str:
	if question is None or not question.strip():
		raise ValueError("question must not be empty")
	return question.strip()

def _extract_text_from_response(payload: Any) -> str:
	if isinstance(payload, str):
		text = payload.strip()
		if text:
			return text

	if isinstance(payload, dict):
		choices = payload.get("choices")
		if isinstance(choices, list) and choices:
			first_choice = choices[0]
			if isinstance(first_choice, dict):
				message = first_choice.get("message")
				if isinstance(message, dict):
					content = message.get("content")
					if isinstance(content, str) and content.strip():
						return content.strip()
					if isinstance(content, list):
						chunks = []
						for item in content:
							if isinstance(item, dict):
								text = item.get("text")
								if isinstance(text, str) and text.strip():
									chunks.append(text.strip())
						if chunks:
							return "\n".join(chunks).strip()

				text = first_choice.get("text")
				if isinstance(text, str) and text.strip():
					return text.strip()

		content = payload.get("content")
		if isinstance(content, str) and content.strip():
			return content.strip()
		if isinstance(content, list):
			chunks = []
			for item in content:
				if isinstance(item, dict):
					text = item.get("text")
					if isinstance(text, str) and text.strip():
						chunks.append(text.strip())
			if chunks:
				return "\n".join(chunks).strip()

		output_text = payload.get("output_text")
		if isinstance(output_text, str) and output_text.strip():
			return output_text.strip()

	raise ValueError(f"Could not extract text from response payload: {payload!r}")


def get_eval_llm(timeout: float = DEFAULT_EVAL_TIMEOUT):
	global _eval_llm, _eval_deployment_name, _eval_timeout_seconds
	if _eval_llm is None or _eval_timeout_seconds != timeout:
		deployment_name = AZURE_EVALUATION_DEPLOYMENT or AZURE_CHAT_DEPLOYMENT
		if not deployment_name:
			raise ValueError(
				"No deployment configured. Set AZURE_EVALUATION_DEPLOYMENT or AZURE_CHAT_DEPLOYMENT in .env"
			)

		_eval_deployment_name = deployment_name
		_eval_llm = AzureChatOpenAI(
			azure_deployment=deployment_name,
			temperature=0,
			api_version="2024-08-01-preview",
			timeout=timeout,
		)
		_eval_timeout_seconds = timeout
	return _eval_llm


def evaluate_ground_truth(
	question: str,
	generated_answer: str,
	ground_truth: str,
	timeout: float = DEFAULT_EVAL_TIMEOUT,
	max_retries: int = DEFAULT_MAX_RETRIES,
	rate_limit_delay: float = DEFAULT_RATE_LIMIT_DELAY,
) -> dict:
	"""
	Evaluates the generated answer against the ground truth using GPT.

	Returns:
		dict: {
			"precision": float (1.0, 0.5, or 0.0),
			"comment": str (explanation if score is 0.5, otherwise empty)
		}
	"""
	eval_template = """ You are an expert evaluator for agricultural data questions.
                        Your task is to read the Question and understand what is being asked, the actual Answer, and the Generated Answer and determine accuracy.

                        Scoring Rules:
                        - Score 1.0: If the generated answer accurately explains all key information in the actual answer and satisfy the question rate as 1.0. Wording of both answers do not need to be exactly same. First understand the question and what it asks, then note what actual answer from the given answer is and then judge whether the generated answer conveys the same meaning. Note that generated answer is comparatively long because it provide descriptive answer based on direct facts while actual answer provide only direct answer for the question. 
                        - Score 0.5: The generated answer is partly correct, but it misses important information, contains minor errors, or is incomplete. If the score is 0.5, you MUST provide a detailed comment explaining: What information is missing, What values are incorrect, What needs to be added or corrected
                        - Score 0.0: The generated answer is incorrect, contradicts the ground truth, If a generated answer has some correct information but also contradicts the actual answer or does not satisfy the question. If the score is 0.0, You must provide a detailed comment explaining: -    What wrong in the answer

                        - If the question actual answer itself indicates missing or unavailable data (e.g., contains NaN, 'Trial failed', 'insufficient information'), treat it as a null-check question. For these kinds of questions If the generated answer still avoids answering and aligns with the ground truth idea, score it as 1.0. If it provides a substantive answer when it should not, score it as 0.0.

                        Return JSON format:
                        {{  "reasoning": "<1) What the question asks, 2) What the actual answer states, 3) What the generated answer covers, 4) Why this score>",
                            "precision": <score as float: 1.0, 0.5, or 0.0>,
                            "comment": "<required for 0.5 and 0.0, empty string for 1.0>"
                        }}

                        QUESTION:
                        {question}

                        actual ANSWER:
                        {ground_truth}

                        GENERATED ANSWER:
                        {generated_answer}

                        EVALUATION:
                    """



	try:
		llm = get_eval_llm(timeout=timeout)
		prompt = ChatPromptTemplate.from_template(eval_template)
		chain = prompt | llm | JsonOutputParser()

		def _invoke_eval_chain() -> dict:
			return chain.invoke({
				"question": question,
				"generated_answer": generated_answer,
				"ground_truth": ground_truth,
			})

		result = _call_with_retry(
			_invoke_eval_chain,
			max_retries=max_retries,
			delay_seconds=rate_limit_delay,
		)

		return {
			"precision": result.get("precision", 0.0),
			"comment": result.get("comment", "")
		}
	except Exception as exc:
		print(f"Error in ground truth evaluation: {exc}")
		return {
			"precision": 0.0,
			"comment": f"Evaluation error: {str(exc)}"
		}


def evaluate_with_ground_truth(
	input_file: str = None,
	output_file: str = None,
	rate_limit_delay: float = DEFAULT_RATE_LIMIT_DELAY,
	max_retries: int = DEFAULT_MAX_RETRIES,
	eval_timeout: float = DEFAULT_EVAL_TIMEOUT,
):
	"""
	Evaluates OpenAI and Claude answers against ground truth using GPT.
	Reads answered Excel file and adds precision/comment columns for both models.
	Evaluations are mutually exclusive - each model is evaluated separately.

	Args:
		input_file: Path to answered Excel file (default: DEFAULT_BENCHMARK_OUTPUT_FILE)
		output_file: Path to save evaluated file (default: DEFAULT_BENCHMARK_EVAL_OUTPUT_FILE)
	"""
	if input_file is None:
		input_file = DEFAULT_BENCHMARK_OUTPUT_FILE
	if output_file is None:
		output_file = DEFAULT_BENCHMARK_EVAL_OUTPUT_FILE

	print(f"Loading data from {input_file}...")
	df = pd.read_excel(input_file)

	print(f"Starting ground truth evaluation on {len(df)} questions...")
	print("-" * 50)

	try:
		llm = get_eval_llm(timeout=eval_timeout)
		_call_with_retry(
			llm.invoke,
			"Reply with OK",
			max_retries=max_retries,
			delay_seconds=rate_limit_delay,
		)
		print(f"Using evaluation deployment: {_eval_deployment_name}")
	except Exception as exc:
		print("Ground truth evaluation aborted.")
		print(
			"Reason: Could not access evaluation deployment. "
			"Please verify AZURE_EVALUATION_DEPLOYMENT in .env or remove it to fallback to AZURE_CHAT_DEPLOYMENT."
		)
		print(f"Error: {exc}")
		return

	# Initialize OpenAI evaluation columns
	if "openai_truth_precision" not in df.columns:
		df["openai_truth_precision"] = 0.0
	if "openai_comment" not in df.columns:
		df["openai_comment"] = ""

	# Initialize Claude evaluation columns
	if "claude_truth_precision" not in df.columns:
		df["claude_truth_precision"] = 0.0
	if "claude_comment" not in df.columns:
		df["claude_comment"] = ""

	df["openai_comment"] = df["openai_comment"].astype("string")
	df["claude_comment"] = df["claude_comment"].astype("string")

	# Check required columns
	required_columns = ["Question", "Actual Answer"]
	missing_columns = [col for col in required_columns if col not in df.columns]
	if missing_columns:
		print(f"Error: Missing required columns: {missing_columns}")
		return

	# Check if at least one model answer column exists
	has_openai_col = "OpenAI Answer" in df.columns
	has_claude_col = "Claude Answer" in df.columns
	if not has_openai_col and not has_claude_col:
		print("Error: At least one of 'OpenAI Answer' or 'Claude Answer' columns is required")
		return

	for index, row in df.iterrows():
		question = row["Question"]

		if pd.isna(row["Actual Answer"]):
			print(f"Skipping Q{index + 1}: Missing ground truth")
			continue

		ground_truth = str(row["Actual Answer"])
		print(f"Evaluating Q{index + 1}: {str(question)[:50]}...")

		# Evaluate OpenAI Answer (mutually exclusive)
		if has_openai_col:
			if pd.notna(row["OpenAI Answer"]):
				openai_answer = str(row["OpenAI Answer"])
				try:
					eval_result = evaluate_ground_truth(
						question,
						openai_answer,
						ground_truth,
						timeout=eval_timeout,
						max_retries=max_retries,
						rate_limit_delay=rate_limit_delay,
					)
					df.at[index, "openai_truth_precision"] = eval_result["precision"]
					df.at[index, "openai_comment"] = eval_result["comment"]
				except Exception as exc:
					print(f"  Error evaluating OpenAI answer for Q{index + 1}: {exc}")
					df.at[index, "openai_truth_precision"] = 0.0
					df.at[index, "openai_comment"] = f"Evaluation failed: {str(exc)}"
			else:
				df.at[index, "openai_truth_precision"] = 0.0
				df.at[index, "openai_comment"] = "Missing OpenAI Answer"

		# Evaluate Claude Answer (mutually exclusive)
		if has_claude_col:
			df.at[index, "claude_truth_precision"] = 0.0
			df.at[index, "claude_comment"] = "Missing Claude Answer"
			# if pd.notna(row["Claude Answer"]):
			# 	claude_answer = str(row["Claude Answer"])
			# 	# Skip evaluation if Claude answer is placeholder value "None"
			# 	if claude_answer.strip().lower() != "none":
			# 		try:
			# 			eval_result = evaluate_ground_truth(
			# 				question,
			# 				claude_answer,
			# 				ground_truth,
			# 				timeout=eval_timeout,
			# 				max_retries=max_retries,
			# 				rate_limit_delay=rate_limit_delay,
			# 			)
			# 			df.at[index, "claude_truth_precision"] = eval_result["precision"]
			# 			df.at[index, "claude_comment"] = eval_result["comment"]
			# 		except Exception as exc:
			# 			print(f"  Error evaluating Claude answer for Q{index + 1}: {exc}")
			# 			df.at[index, "claude_truth_precision"] = 0.0
			# 			df.at[index, "claude_comment"] = f"Evaluation failed: {str(exc)}"
			# 	else:
			# 		df.at[index, "claude_truth_precision"] = 0.0
			# 		df.at[index, "claude_comment"] = "Claude answer not available"
			# else:
			# 	df.at[index, "claude_truth_precision"] = 0.0
			# 	df.at[index, "claude_comment"] = "Missing Claude Answer"

		if index % 5 == 0:
			df.to_excel(output_file, index=False)

	df.to_excel(output_file, index=False)
	print("-" * 50)
	print(f"Ground truth evaluation complete. Results saved to {output_file}")


# ---------------------------- Main Functions -------------------------------
def call_azure_openai_gpt(
	question: str,
	system_prompt: str = DEFAULT_SYSTEM_PROMPT,
	temperature: float = 0.0,
	max_tokens: Optional[int] = None,
	deployment_name: Optional[str] = None,
	api_version: Optional[str] = None,
	max_retries: int = DEFAULT_MAX_RETRIES,
	rate_limit_delay: float = DEFAULT_RATE_LIMIT_DELAY,
) -> str:
	"""Call an Azure OpenAI GPT deployment and return the model answer."""

	question = _require_question(question)
	endpoint = _get_env_value("AZURE_OPENAI_ENDPOINT")
	api_key = _get_env_value("AZURE_OPENAI_API_KEY")
	deployment = deployment_name or _get_env_value("AZURE_CHAT_DEPLOYMENT", "AZURE_OPENAI_CHAT_DEPLOYMENT")

	missing = [
		name
		for name, value in [
			("AZURE_OPENAI_ENDPOINT", endpoint),
			("AZURE_OPENAI_API_KEY", api_key),
			("AZURE_CHAT_DEPLOYMENT", deployment),
		]
		if not value
	]
	if missing:
		raise ValueError(f"Missing required Azure OpenAI environment values: {', '.join(missing)}")

	def _make_call():
		model_kwargs = {
			"azure_deployment": deployment,
			"openai_api_key": api_key,
			"azure_endpoint": endpoint,
			"api_version": api_version or DEFAULT_OPENAI_API_VERSION,
			"temperature": temperature,
		}
		if max_tokens is not None:
			model_kwargs["max_tokens"] = max_tokens

		llm = AzureChatOpenAI(**model_kwargs)
		response = llm.invoke([("system", system_prompt), ("human", question)])
		content = getattr(response, "content", None)
		if isinstance(content, str) and content.strip():
			return content.strip()
		return str(response).strip()

	try:
		return _call_with_retry(
			_make_call,
			max_retries=max_retries,
			delay_seconds=rate_limit_delay,
		)
	except Exception as exc:
		raise RuntimeError(f"Failed to call Azure OpenAI GPT after {max_retries + 1} attempts: {exc}") from exc


def call_azure_claude(
	question: str,
	system_prompt: str = DEFAULT_SYSTEM_PROMPT,
	temperature: float = 0.0,
	max_tokens: int = 1024,
	endpoint: Optional[str] = None,
	api_key: Optional[str] = None,
	api_version: Optional[str] = None,
	model: Optional[str] = None,
	timeout: int = 60,
	max_retries: int = DEFAULT_MAX_RETRIES,
	rate_limit_delay: float = DEFAULT_RATE_LIMIT_DELAY,
) -> str:
	"""Call an Azure-hosted Claude endpoint and return the model answer."""

	question = _require_question(question)
	resolved_endpoint = endpoint or _get_env_value("AZURE_CLAUDE_ENDPOINT", "AZURE_AI_INFERENCE_ENDPOINT")
	if resolved_endpoint:
		resolved_endpoint = resolved_endpoint.rstrip("/")
	api_key = api_key or _get_env_value("AZURE_CLAUDE_API_KEY", "AZURE_AI_INFERENCE_KEY")
	api_version = api_version or DEFAULT_CLAUDE_API_VERSION

	missing = [
		name
		for name, value in [
			("AZURE_CLAUDE_ENDPOINT", resolved_endpoint),
			("AZURE_CLAUDE_API_KEY", api_key),
		]
		if not value
	]
	if missing:
		raise ValueError(
			"Missing required Azure Claude environment values: " + ", ".join(missing)
		)

	def _make_call():
		url = f"{resolved_endpoint}/chat/completions"
		if api_version:
			url = f"{url}?api-version={api_version}"

		payload: dict[str, Any] = {
			"messages": [
				{"role": "system", "content": system_prompt},
				{"role": "user", "content": question},
			],
			"temperature": temperature,
			"max_tokens": max_tokens,
		}
		if model:
			payload["model"] = model

		headers = {
			"Content-Type": "application/json",
			"api-key": api_key,
		}

		response = requests.post(url, headers=headers, json=payload, timeout=timeout)
		response.raise_for_status()
		return _extract_text_from_response(response.json())

	try:
		return _call_with_retry(
			_make_call,
			max_retries=max_retries,
			delay_seconds=rate_limit_delay,
		)
	except requests.RequestException as exc:
		raise RuntimeError(f"Failed to call Azure Claude endpoint after {max_retries + 1} attempts: {exc}") from exc


def run_general_llm_benchmark(
	input_file: str = DEFAULT_BENCHMARK_INPUT_FILE,
	output_file: str = DEFAULT_BENCHMARK_OUTPUT_FILE,
	save_every: int = 5,
	rate_limit_delay: float = DEFAULT_RATE_LIMIT_DELAY,
	max_retries: int = DEFAULT_MAX_RETRIES,
) -> str:
	"""
	Run a benchmark question set through Azure OpenAI GPT and Azure Claude.
	Saves results into a single Excel file and returns the output file path.
	"""
	input_file = _resolve_data_path(input_file)
	output_file = _resolve_data_path(output_file)
	logger.info("Loading benchmark input file: %s", input_file)
	df = pd.read_excel(input_file)

	if "Question" not in df.columns:
		raise ValueError("Input file must contain a 'Question' column")

	for col in ["OpenAI Answer", "Claude Answer", "OpenAI Error", "Claude Error"]:
		if col not in df.columns:
			df[col] = ""
		df[col] = df[col].astype("string")

	logger.info("Starting General LLM benchmark on %d questions", len(df))
	logger.info(f"Rate limit delay: {rate_limit_delay}s, Max retries: {max_retries}")

	for index, row in df.iterrows():
		question = str(row.get("Question", "")).strip()
		if not question:
			logger.warning("Skipping row %d due to empty question", index + 1)
			continue

		logger.info("Processing Q%d/%d", index + 1, len(df))

		try:
			df.at[index, "OpenAI Answer"] = call_azure_openai_gpt(
				question,
				max_retries=max_retries,
				rate_limit_delay=rate_limit_delay,
			)
			df.at[index, "OpenAI Error"] = ""
		except Exception as exc:
			df.at[index, "OpenAI Answer"] = ""
			df.at[index, "OpenAI Error"] = str(exc)
			logger.warning("OpenAI call failed for Q%d: %s", index + 1, exc)

		try:
			df.at[index, "Claude Answer"] = "None" #call_azure_claude(question, max_retries=max_retries, rate_limit_delay=rate_limit_delay)
			df.at[index, "Claude Error"] = ""
		except Exception as exc:
			df.at[index, "Claude Answer"] = ""
			df.at[index, "Claude Error"] = str(exc)
			logger.warning("Claude call failed for Q%d: %s", index + 1, exc)

		if save_every > 0 and index % save_every == 0:
			df.to_excel(output_file, index=False)
			logger.info(f"Progress saved at Q{index + 1}")

	df.to_excel(output_file, index=False)
	logger.info("General LLM benchmark complete. Saved: %s", output_file)
	return output_file


def calculate_accuracy(evaluated_file: str) -> dict:
	"""
	Calculate accuracy metrics for OpenAI and Claude answers from evaluated results.
	Groups results by Stratum and calculates metrics separately for each stratum.
	Counts 1.0, 0.5, and 0.0 scores and calculates accuracy as: count(1.0) / total_questions_in_stratum
	
	Args:
		evaluated_file: Path to the evaluated Excel file with precision columns
		
	Returns:
		dict: Accuracy metrics grouped by stratum for both models
	"""
	evaluated_file = _resolve_data_path(evaluated_file)
	df = pd.read_excel(evaluated_file)
	total_questions = len(df)
	
	results = {}
	
	# Check if Stratum column exists
	has_stratum = "Stratum" in df.columns
	
	if not has_stratum:
		print("Warning: 'Stratum' column not found. Calculating overall accuracy only.")
	
	# OpenAI metrics
	if "openai_truth_precision" in df.columns:
		print("\n" + "=" * 60)
		print("=== OpenAI Results ===")
		print("=" * 60)
		
		openai_precision = df["openai_truth_precision"]
		openai_full = (openai_precision == 1.0).sum()
		openai_partial = (openai_precision == 0.5).sum()
		openai_wrong = (openai_precision == 0.0).sum()
		openai_accuracy = openai_full / total_questions if total_questions > 0 else 0.0
		
		results["openai"] = {
			"overall": {
				"full_correct": int(openai_full),
				"partial_correct": int(openai_partial),
				"incorrect": int(openai_wrong),
				"accuracy": float(openai_accuracy),
				"total_questions": total_questions
			},
			"by_stratum": {}
		}
		
		print(f"\n--- Overall OpenAI Results ---")
		print(f"Correct (1.0): {openai_full}")
		print(f"Partial (0.5): {openai_partial}")
		print(f"Incorrect (0.0): {openai_wrong}")
		print(f"Accuracy: {openai_accuracy:.2%} ({openai_full}/{total_questions})")
		
		# Group by Stratum if available
		if has_stratum:
			print(f"\n--- OpenAI Results by Stratum ---")
			for stratum in sorted(df["Stratum"].unique()):
				stratum_df = df[df["Stratum"] == stratum]
				stratum_precision = stratum_df["openai_truth_precision"]
				stratum_full = (stratum_precision == 1.0).sum()
				stratum_partial = (stratum_precision == 0.5).sum()
				stratum_wrong = (stratum_precision == 0.0).sum()
				stratum_total = len(stratum_df)
				stratum_accuracy = stratum_full / stratum_total if stratum_total > 0 else 0.0
				
				results["openai"]["by_stratum"][stratum] = {
					"full_correct": int(stratum_full),
					"partial_correct": int(stratum_partial),
					"incorrect": int(stratum_wrong),
					"accuracy": float(stratum_accuracy),
					"total_questions": stratum_total
				}
				
				print(f"\nStratum: {stratum}")
				print(f"  Correct (1.0): {stratum_full}")
				print(f"  Partial (0.5): {stratum_partial}")
				print(f"  Incorrect (0.0): {stratum_wrong}")
				print(f"  Accuracy: {stratum_accuracy:.2%} ({stratum_full}/{stratum_total})")
	
	# Claude metrics
	if "claude_truth_precision" in df.columns:
		print("\n" + "=" * 60)
		print("=== Claude Results ===")
		print("=" * 60)
		
		claude_precision = df["claude_truth_precision"]
		claude_full = (claude_precision == 1.0).sum()
		claude_partial = (claude_precision == 0.5).sum()
		claude_wrong = (claude_precision == 0.0).sum()
		claude_accuracy = claude_full / total_questions if total_questions > 0 else 0.0
		
		results["claude"] = {
			"overall": {
				"full_correct": int(claude_full),
				"partial_correct": int(claude_partial),
				"incorrect": int(claude_wrong),
				"accuracy": float(claude_accuracy),
				"total_questions": total_questions
			},
			"by_stratum": {}
		}
		
		print(f"\n--- Overall Claude Results ---")
		print(f"Correct (1.0): {claude_full}")
		print(f"Partial (0.5): {claude_partial}")
		print(f"Incorrect (0.0): {claude_wrong}")
		print(f"Accuracy: {claude_accuracy:.2%} ({claude_full}/{total_questions})")
		
		# Group by Stratum if available
		if has_stratum:
			print(f"\n--- Claude Results by Stratum ---")
			for stratum in sorted(df["Stratum"].unique()):
				stratum_df = df[df["Stratum"] == stratum]
				stratum_precision = stratum_df["claude_truth_precision"]
				stratum_full = (stratum_precision == 1.0).sum()
				stratum_partial = (stratum_precision == 0.5).sum()
				stratum_wrong = (stratum_precision == 0.0).sum()
				stratum_total = len(stratum_df)
				stratum_accuracy = stratum_full / stratum_total if stratum_total > 0 else 0.0
				
				results["claude"]["by_stratum"][stratum] = {
					"full_correct": int(stratum_full),
					"partial_correct": int(stratum_partial),
					"incorrect": int(stratum_wrong),
					"accuracy": float(stratum_accuracy),
					"total_questions": stratum_total
				}
				
				print(f"\nStratum: {stratum}")
				print(f"  Correct (1.0): {stratum_full}")
				print(f"  Partial (0.5): {stratum_partial}")
				print(f"  Incorrect (0.0): {stratum_wrong}")
				print(f"  Accuracy: {stratum_accuracy:.2%} ({stratum_full}/{stratum_total})")
	
	print("\n" + "=" * 60)
	return results


__all__ = [
	"call_azure_openai_gpt",
	"call_azure_claude",
	"run_general_llm_benchmark",
	"evaluate_with_ground_truth",
	"calculate_accuracy",
]


if __name__ == "__main__":
	logging.basicConfig(level=logging.INFO)
	
	# --- MINIMAL CHANGE: Updated paths for your new 1_data folder structure ---
	data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../1_data"))
	input_file = os.path.join(data_dir, "RAG_Question_Pool.xlsx")
	output_file_answered = os.path.join(data_dir, "RAG_Question_Pool_answered.xlsx")
	output_file_answered_processed = os.path.join(data_dir, "RAG_Question_Pool_answered_processed.xlsx")
	# --------------------------------------------------------------------------

	# Run benchmark with rate limiting enabled
	# Adjust rate_limit_delay based on your Azure API tier:
	# - Free tier: 3-6 calls/min → use 10-20s delay
	# - Standard tier: 120 calls/min → use 0.5s delay  
	# - Premium tier: higher limits → use 0.1-0.5s delay
	# result_path = run_general_llm_benchmark(
	# 	input_file=input_file,
	# 	output_file=output_file_answered,
	# 	save_every=5,
	# 	rate_limit_delay=0.5,  # Adjust this based on your API rate limit
	# 	max_retries=3,  # Automatically retry on rate limit errors
	# )
	evaluate_with_ground_truth(
		input_file=output_file_answered,
		output_file=output_file_answered_processed,
	)
	calculate_accuracy(output_file_answered_processed)
	# print(result_path)