import asyncio
import json
import os
import re
from typing import Any, Dict, List, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from MCP_code import get_mcp_tools


PLAN_SYSTEM = """Break the user goal into an ordered JSON list of steps.
Each step MUST follow this EXACT schema:
	{"step": int, "description": str, "tool": str or null, "args": dict or null}

Rules:
- tool must be ONLY the tool name (string) or null.
- args must be a JSON object with exact argument names or null.
- Never put parentheses in tool (e.g., use "search_web", not "search_web('x')").
- Use double quotes for all strings.
- Keep descriptions short and specific to the user goal.
- Do NOT invent unrelated topics (e.g., budgets) unless explicitly requested.
- If a city is required but not provided, add a step to request it.
- Use tools only when they match the step intent.

Available MCP tools and their EXACT argument names:
	- search_web(query: str)
	- search_news(query: str)
	- add(a: float, b: float)
	- subtract(a: float, b: float)
	- multiply(a: float, b: float)
	- divide(a: float, b: float)
	- power(base: float, exponent: float)
	- square_root(number: float)
	- calculator(expression: str)
	- get_current_weather(city: str)
	- get_weather_forecast(city: str, days: int)

Use null for tool/args on synthesis or writing steps.
Return ONLY a valid JSON array. No markdown, no explanation."""


SUMMARY_SYSTEM = """You are summarizing an event-planning workflow.
Only use information provided in the context.
If a required input is missing (e.g., city), clearly state it.
If asked to determine the event type/theme, propose a neutral outdoor theme based on the goal.
Keep the summary concise and structured with short bullet points."""


class AgentState(TypedDict):
	goal: str
	plan: List[Dict[str, Any]]
	current_step: int
	results: List[Dict[str, str]]


TOOL_ARG_MAP: Dict[str, List[str]] = {
	"search_web": ["query"],
	"search_news": ["query"],
	"add": ["a", "b"],
	"subtract": ["a", "b"],
	"multiply": ["a", "b"],
	"divide": ["a", "b"],
	"power": ["base", "exponent"],
	"square_root": ["number"],
	"calculator": ["expression"],
	"get_current_weather": ["city"],
	"get_weather_forecast": ["city", "days"],
}


def _create_llm():
	ollama_model = os.getenv("OLLAMA_MODEL")
	if ollama_model:
		return ChatOllama(model=ollama_model, temperature=0)
	if os.getenv("GOOGLE_API_KEY"):
		return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
	if os.getenv("ANTHROPIC_API_KEY"):
		return ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0)
	return ChatOllama(model="llama3", temperature=0)


llm = _create_llm()
_TOOLS_CACHE: Dict[str, Any] = {}


async def _get_tools_map() -> Dict[str, Any]:
	if "tools_map" in _TOOLS_CACHE:
		return _TOOLS_CACHE["tools_map"]
	_, tools_map = await get_mcp_tools(["search", "math", "weather"])
	_TOOLS_CACHE["tools_map"] = tools_map
	return tools_map


def safe_args(tool_name: str, raw_args: Dict[str, Any] | None) -> Dict[str, Any]:
	expected = TOOL_ARG_MAP.get(tool_name, [])
	if not raw_args:
		return {}
	if all(key in raw_args for key in expected):
		if tool_name == "get_weather_forecast":
			coerced = dict(raw_args)
			try:
				coerced["days"] = int(coerced.get("days", 3))
			except (TypeError, ValueError):
				coerced["days"] = 3
			return coerced
		return raw_args
	if len(expected) == 1:
		first_val = next(iter(raw_args.values()), "")
		return {expected[0]: first_val}
	if len(expected) == 2 and len(raw_args) == 2:
		values = list(raw_args.values())
		if tool_name == "get_weather_forecast":
			try:
				values[1] = int(values[1])
			except (TypeError, ValueError):
				values[1] = 3
		return {expected[0]: values[0], expected[1]: values[1]}
	return raw_args


def _extract_attendees(goal: str) -> int | None:
	match = re.search(r"(\d{2,6})\s*(people|attendees|guests)", goal, re.IGNORECASE)
	if match:
		return int(match.group(1))
	match = re.search(r"\b(\d{2,6})\b", goal)
	if match:
		return int(match.group(1))
	return None


def _extract_city(goal: str) -> str | None:
	match = re.search(r"\b(in|at)\s+([A-Za-z][A-Za-z\s]+)", goal)
	if not match:
		return None
	city = match.group(2).strip()
	if len(city.split()) > 4:
		return None
	return city


def _extract_first_number(text: str) -> float | None:
	match = re.search(r"(\d+(?:\.\d+)?)", text)
	if not match:
		return None
	try:
		return float(match.group(1))
	except ValueError:
		return None


def _extract_result_value(text: str) -> float | None:
	match = re.search(r"=\s*(\d+(?:\.\d+)?)", text)
	if match:
		try:
			return float(match.group(1))
		except ValueError:
			return None
	return _extract_first_number(text)


def _extract_ticket_prices(text: str) -> tuple[str | None, List[float]]:
	prices: List[float] = []
	currency = None
	for match in re.finditer(r"([$£€])\s*(\d+(?:\.\d+)?)", text):
		currency = match.group(1)
		prices.append(float(match.group(2)))
	for match in re.finditer(r"\bUSD\s*(\d+(?:\.\d+)?)\b", text, re.IGNORECASE):
		currency = "USD"
		prices.append(float(match.group(1)))
	return currency, prices


def _build_ticket_queries(goal: str, base_query: str | None) -> List[str]:
	city = _extract_city(goal)
	city_text = f" {city}" if city else ""
	queries = [q for q in [base_query] if q]
	queries.extend([
		f"outdoor event ticket price{city_text}",
		f"festival ticket price{city_text}",
		f"community event ticket price{city_text}",
	])
	return list(dict.fromkeys(q.strip() for q in queries if q.strip()))


def _infer_tool(description: str) -> str | None:
	text = description.lower()
	if "summarize" in text or "summary" in text:
		return None
	if "weather" in text or "forecast" in text:
		return "get_weather_forecast" if "forecast" in text else "get_current_weather"
	if "ticket" in text or "price" in text:
		return "search_web"
	if "tables" in text or "chairs" in text or "seating" in text:
		return "calculator"
	return None


def _build_args(tool_name: str, description: str, goal: str) -> Dict[str, Any]:
	if tool_name in ("get_current_weather", "get_weather_forecast"):
		city = _extract_city(goal)
		args: Dict[str, Any] = {"city": city} if city else {}
		if tool_name == "get_weather_forecast":
			args.setdefault("days", 3)
		return args
	if tool_name == "search_web":
		attendees = _extract_attendees(goal)
		count_text = f" for {attendees} people" if attendees else ""
		city = _extract_city(goal)
		city_text = f" in {city}" if city else ""
		query = f"average ticket price outdoor event{count_text}{city_text}"
		return {"query": query}
	if tool_name == "calculator":
		attendees = _extract_attendees(goal)
		if attendees:
			# 8 chairs per table is a common heuristic; keep formula explicit.
			return {"expression": f"ceil({attendees}/8)"}
	return {}


def _coerce_plan(plan: List[Dict[str, Any]], goal: str) -> List[Dict[str, Any]]:
	coerced = []
	for idx, step in enumerate(plan):
		desc = step.get("description", "")
		tool_name = step.get("tool")
		inferred = _infer_tool(desc)
		if inferred and inferred != tool_name:
			tool_name = inferred
		args = step.get("args") if isinstance(step.get("args"), dict) else {}
		if tool_name and not args:
			args = _build_args(tool_name, desc, goal)
		if tool_name in ("get_current_weather", "get_weather_forecast") and not args.get("city"):
			tool_name = None
			args = None
			desc = "Provide the event city so weather can be checked."
		coerced.append({
			"step": step.get("step", idx + 1),
			"description": desc,
			"tool": tool_name,
			"args": args,
		})
	return coerced


def _parse_tool_call(tool_value: str) -> tuple[str, Dict[str, Any]]:
	match = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*\((.*)\)\s*$", tool_value)
	if not match:
		return tool_value, {}
	tool_name = match.group(1)
	raw_args = match.group(2).strip()
	if not raw_args:
		return tool_name, {}
	if tool_name in TOOL_ARG_MAP and len(TOOL_ARG_MAP[tool_name]) == 1:
		clean_arg = raw_args.strip().strip("\"").strip("'")
		return tool_name, {TOOL_ARG_MAP[tool_name][0]: clean_arg}
	return tool_name, {"value": raw_args}


def normalize_plan(raw_plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	normalized = []
	for idx, step in enumerate(raw_plan):
		tool_value = step.get("tool")
		args_value = step.get("args")
		if isinstance(tool_value, str) and "(" in tool_value and ")" in tool_value:
			tool_name, parsed_args = _parse_tool_call(tool_value)
			tool_value = tool_name
			if not args_value:
				args_value = parsed_args
		if tool_value not in TOOL_ARG_MAP:
			tool_value = None
			args_value = None
		if tool_value and not isinstance(args_value, dict):
			args_value = {}
		normalized.append({
			"step": step.get("step", idx + 1),
			"description": step.get("description", ""),
			"tool": tool_value,
			"args": args_value,
		})
	return normalized


async def planner_node(state: AgentState) -> AgentState:
	plan_resp = llm.invoke([
		SystemMessage(content=PLAN_SYSTEM),
		HumanMessage(content=state["goal"]),
	])
	raw_text = plan_resp.content if isinstance(plan_resp.content, str) else plan_resp.content[0].get("text", "")
	clean_json = re.sub(r"```json|```", "", raw_text).strip()
	plan = normalize_plan(json.loads(clean_json))
	plan = _coerce_plan(plan, state["goal"])
	print(f"Plan created with {len(plan)} steps")
	for step in plan:
		print(f"  Step {step.get('step')}: {step.get('description')} | tool={step.get('tool')}")
	return {
		"goal": state["goal"],
		"plan": plan,
		"current_step": 0,
		"results": [],
	}


async def executor_node(state: AgentState) -> AgentState:
	plan = state["plan"]
	idx = state["current_step"]
	if idx >= len(plan):
		return state

	step = plan[idx]
	tool_name = step.get("tool")
	result = ""
	print(f"Running step {step.get('step', idx + 1)}: {step.get('description')}")

	tools_map = await _get_tools_map()
	if tool_name and tool_name in tools_map:
		corrected = safe_args(tool_name, step.get("args") or {})
		result = await tools_map[tool_name].ainvoke(corrected)
		if tool_name == "search_web" and "ticket" in step.get("description", "").lower():
			queries = _build_ticket_queries(state["goal"], corrected.get("query"))
			all_text = []
			for query in queries:
				search_result = await tools_map["search_web"].ainvoke({"query": query})
				all_text.append(str(search_result))
			combined = "\n\n".join(all_text)
			currency, prices = _extract_ticket_prices(combined)
			if prices:
				avg_price = sum(prices) / len(prices)
				currency_label = currency if currency else ""
				result = f"{combined}\n\nEstimated ticket price: {currency_label} {avg_price:.2f}"
			else:
				result = f"{combined}\n\nEstimated ticket price: Not enough pricing data in search results."
		if tool_name == "calculator" and "tables" in step.get("description", "").lower():
			attendees = _extract_attendees(state["goal"])
			if attendees:
				table_count = _extract_result_value(str(result))
				if table_count is not None:
					result = f"{result}\nTables needed = {int(round(table_count))}"
				result = f"{result}\nChairs needed = {attendees}"
	else:
		context = "\n".join(
			[f"Step {r['step']}: {r['result']}" for r in state["results"]]
		)
		response = llm.invoke([
			SystemMessage(content=SUMMARY_SYSTEM),
			HumanMessage(content=f"Goal: {state['goal']}\n\n{step['description']}\n\nContext:\n{context}"),
		])
		result = response.content

	updated_results = list(state["results"])
	updated_results.append(
		{
			"step": step.get("step", idx + 1),
			"description": step.get("description", ""),
			"result": str(result),
		}
	)
	print(f"  Result: {str(result)[:200]}")

	return {
		"goal": state["goal"],
		"plan": plan,
		"current_step": idx + 1,
		"results": updated_results,
	}


def should_continue(state: AgentState) -> str:
	if state["current_step"] >= len(state["plan"]):
		return "end"
	return "continue"


def build_graph():
	graph = StateGraph(AgentState)
	graph.add_node("planner", planner_node)
	graph.add_node("executor", executor_node)
	graph.add_edge(START, "planner")
	graph.add_edge("planner", "executor")
	graph.add_conditional_edges(
		"executor",
		should_continue,
		{
			"continue": "executor",
			"end": END,
		},
	)
	return graph.compile()


app = build_graph()


async def run_goal(goal: str) -> List[Dict[str, str]]:
	state: AgentState = {
		"goal": goal,
		"plan": [],
		"current_step": 0,
		"results": [],
	}
	final_state = await app.ainvoke(state)
	return final_state["results"]


if __name__ == "__main__":
	async def _main():
		results = await run_goal(
			"Plan an outdoor event for 150 people: calculate tables/chairs, find average ticket price, check weather, and summarize."
		)
		for r in results:
			print(f"Step {r['step']}: {r['result']}")

	asyncio.run(_main())
