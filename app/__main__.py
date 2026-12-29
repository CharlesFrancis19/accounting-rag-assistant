"""Command-line interface.

Usage:
    python -m app "What is the GST rate in New Zealand?"
    python -m app --k 6 "How does bank reconciliation work?"
"""

from __future__ import annotations

import argparse
import sys

from app.rag import AccountingAssistant


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="accounting-rag",
        description="Ask the Accounting RAG Assistant a question.",
    )
    parser.add_argument("question", help="The accounting question to ask.")
    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="How many source chunks to retrieve (default: 4).",
    )
    args = parser.parse_args(argv)

    assistant = AccountingAssistant()
    result = assistant.ask(args.question, k=args.k)

    print(result["answer"])
    if result["sources"]:
        print("\nSources:")
        for source in result["sources"]:
            print(
                f"  - {source['document']} (chunk {source['chunk']}, "
                f"score {source['score']})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
