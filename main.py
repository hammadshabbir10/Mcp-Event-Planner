import asyncio
import sys

from graph import run_goal


def _get_goal() -> str:
	if len(sys.argv) > 1:
		return " ".join(sys.argv[1:]).strip()
	return input("Enter goal: ").strip()


if __name__ == "__main__":
	goal = _get_goal()
	results = asyncio.run(run_goal(goal))
	for item in results:
		print(f"Step {item['step']}: {item['result']}")
	output_path = "result.txt"
	with open(output_path, "w", encoding="utf-8") as file:
		file.write(f"Goal: {goal}\n")
		file.write("\n")
		for item in results:
			file.write(f"Step {item['step']}: {item['result']}\n")
