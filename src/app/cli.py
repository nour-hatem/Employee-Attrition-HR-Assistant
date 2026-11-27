"""Minimal CLI entry point."""


def main() -> None:
    print("Employee Attrition HR Assistant scaffold")
    print("Configure the LLM, ML model, ChromaDB, and Neo4j before running live queries.")
    question = input("Question (or press Enter to exit): ").strip()
    if question:
        print("No agent graph is configured yet. See README.md for implementation order.")


if __name__ == "__main__":
    main()
