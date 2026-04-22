import json
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent


def load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file(BASE_DIR / ".env")

app = FastAPI()
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key) if api_key else None

SYSTEM_PROMPT = """
You are a helpful support agent.
Use tools when needed to get factual data.
Do not make up order status.
If the tool does not return a result, say so clearly.
""".strip()

previous_response_id = None


def get_order_status(order_id: str) -> str:
    fake_db = {
        "1001": "Order 1001 is packed and ready to ship.",
        "1002": "Order 1002 was delivered yesterday.",
        "1003": "Order 1003 is delayed due to weather.",
    }
    return fake_db.get(order_id, f"No order found for {order_id}.")


TOOLS = [
    {
        "type": "function",
        "name": "get_order_status",
        "description": "Look up the current status of a customer order by order ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The customer's order ID",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    }
]


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/chat")
async def chat(request: Request):
    global previous_response_id

    if client is None:
        return JSONResponse(
            {"error": "OPENAI_API_KEY is missing on the server."},
            status_code=500,
        )

    data = await request.json()
    user_message = data.get("message", "").strip()

    if not user_message:
        return JSONResponse({"error": "Message cannot be empty."}, status_code=400)

    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    response = client.responses.create(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=user_message,
        tools=TOOLS,
        previous_response_id=previous_response_id,
    )

    previous_response_id = response.id

    for item in response.output:
        if item.type == "function_call" and item.name == "get_order_status":
            args = json.loads(item.arguments)
            tool_result = get_order_status(args["order_id"])

            followup = client.responses.create(
                model=model,
                previous_response_id=response.id,
                input=[
                    {
                        "type": "function_call_output",
                        "call_id": item.call_id,
                        "output": tool_result,
                    }
                ],
            )

            previous_response_id = followup.id
            return {"reply": followup.output_text}

    return {"reply": response.output_text}
