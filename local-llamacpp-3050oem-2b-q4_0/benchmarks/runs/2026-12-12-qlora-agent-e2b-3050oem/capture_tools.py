"""Capture the exact request ADK/LiteLLM sends (tools, messages) by pointing the agent at a closed port.
    python3 capture_tools.py > adk-request.json"""
import asyncio, json, sys
import litellm
from litellm.integrations.custom_logger import CustomLogger
import adk_agent_tools as T
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

CAP = {}
class Cap(CustomLogger):
    def log_pre_api_call(self, model, messages, kwargs):
        CAP.setdefault("req", kwargs.get("additional_args", {}).get("complete_input_dict"))
litellm.callbacks = [Cap()]
agent = LlmAgent(name="ops", instruction=T.SYSTEM, tools=T.TOOLS,
                 model=LiteLlm(model="openai/gemma", api_base="http://127.0.0.1:9/v1", api_key="none", num_retries=0),
                 generate_content_config=types.GenerateContentConfig(temperature=0, max_output_tokens=1024))
async def main():
    r = InMemoryRunner(agent=agent, app_name="ws"); s = await r.session_service.create_session(app_name="ws", user_id="u")
    try:
        async for _ in r.run_async(user_id="u", session_id=s.id, new_message=types.Content(role="user", parts=[types.Part(text="What port does service billing listen on?")])): pass
    except Exception: pass
asyncio.run(main())
json.dump(CAP.get("req"), sys.stdout, indent=1)
