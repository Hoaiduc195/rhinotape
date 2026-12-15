"""Record and replay an Instructor extraction without credentials or network access.

From the repository root:
    uv run --with 'instructor==1.18.0' python examples/offline_instructor.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import instructor
from openai import OpenAI
from pydantic import BaseModel

from rhinotape import TapeMode, TapeSession


class Order(BaseModel):
    item: str
    quantity: int


def extract(path: Path, mode: TapeMode) -> Order:
    def respond(request: httpx.Request) -> httpx.Response:
        if mode == TapeMode.REPLAY:
            raise RuntimeError("Replay should never reach the mock transport")
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-offline",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"item":"notebook","quantity":3}',
                        },
                    }
                ],
            },
        )

    with (
        TapeSession(path, mode=mode) as tape,
        httpx.Client(transport=httpx.MockTransport(respond), trust_env=False) as http,
    ):
        sdk = OpenAI(api_key="offline", base_url="https://api.openai.com/v1", http_client=http)
        client = instructor.from_openai(sdk, mode=instructor.Mode.JSON)
        order = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Order three notebooks."}],
            response_model=Order,
            max_retries=1,
        )
        # Check the original JSON as well as Instructor's typed result.
        tape.assert_json_schema(Order.model_json_schema())
        return order


def main() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "order.tape.json"
        recorded = extract(path, TapeMode.RECORD)
        replayed = extract(path, TapeMode.REPLAY)
        # Compare the extracted fields, not Instructor's private response metadata.
        expected = {"item": "notebook", "quantity": 3}
        if recorded.model_dump() != expected or replayed.model_dump() != expected:
            raise RuntimeError(f"Unexpected orders: {recorded!r}, {replayed!r}")
        print(f"Offline replay: {replayed.model_dump_json()}")


if __name__ == "__main__":
    main()
