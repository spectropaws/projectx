import asyncio
import json
from langchain_community.llms import LlamaCpp
from openai import AsyncOpenAI
import os
import re
from typing import Protocol

from config import CONFIG
from .prompts import SYSTEM_PROMPT
from .tools import WEB_SEARCH_TOOL
from .utils import clean_response
from ..web_search import WebSearch


class LLMGeneratorBaseClass(Protocol):
    async def generate_nix_config(self, prompt):
        ...


class LLMGeneratorNative(LLMGeneratorBaseClass):
    def __init__(self, model_path="./services/unsloth.Q8_0.gguf"):
        self.model_path = model_path
        self.llm = None
        self._initialize_llm()
    
    def _initialize_llm(self):
        """Initialize the LLaMA model"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        try:
            self.llm = LlamaCpp(
                model_path=self.model_path,
                temperature=0.3,  # Lower temperature for more consistent code generation
                max_tokens=512,   # Increased for longer configurations
                top_p=0.95,
                n_ctx=4096,      # Increased context window
                n_threads=8,
                verbose=False,   # Set to False to reduce noise
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize LLaMA model: {str(e)}")
    
    async def generate_nix_config(self, prompt):
        """Generate NixOS configuration based on user prompt"""
        if not self.llm:
            raise RuntimeError("LLM not initialized")
        
        try:
            # Use the prompt directly since the model is fine-tuned
            response = self.llm(prompt)
            print(f"Raw Response: {response}")
            # Strip common prefixes and clean the response
            # clean_res = clean_response(response)
            clean_res = response 
            print(f"LLM Response: {clean_res}")
            return clean_res
        except Exception as e:
            raise RuntimeError(f"Failed to generate configuration: {str(e)}")
    
    
    def is_model_loaded(self):
        """Check if the model is properly loaded"""
        return self.llm is not None


class LLMGeneratorAPI(LLMGeneratorBaseClass):
    def __init__(self):
        self.client = AsyncOpenAI(
            base_url=CONFIG.LLM_API_URL,
            api_key=CONFIG.LLM_API_KEY,
        )
        self.web_search = WebSearch()
        self.max_tool_iterations = 5


    async def _handle_tool_calls(self, tool_calls, messages):
        for tool_call in tool_calls:
            if tool_call.function.name == "web_search":
                print(f"Web search tool called!")
                args = json.loads(tool_call.function.arguments)
                query = args.get("query")
                limit = args.get("limit", 3)

                search_results = await self.web_search.run(query, limit)

                tool_response = {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": "web_search",
                    "content": search_results or "No results found",
                }

                messages.append(tool_response)

        return messages
        

    async def generate_nix_config(self, prompt: str):
        try:
            messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": prompt,
                }
            ]

            iteration = 0
            while iteration < self.max_tool_iterations:
                response = await self.client.chat.completions.create(
                    model=CONFIG.LLM_API_MODEL_NAME,
                    messages=messages,
                    temperature=0.3,
                )   
                assistant_message = response.choices[0].message

                messages.append({
                    "role": "assistant",
                    "content": assistant_message.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": tc.type,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        } for tc in (assistant_message.tool_calls or [])
                    ] if assistant_message.tool_calls else None
                })

                if assistant_message.tool_calls:
                    messages = await self._handle_tool_calls(assistant_message.tool_calls, messages)
                    iteration += 1
                else:
                    raw_res = assistant_message.content
                    if raw_res:
                        print(f"\n{'='*60}")
                        print(f"RAW RESPONSE (length: {len(raw_res)} chars):")
                        print(f"First 50 chars (repr): {repr(raw_res[:50])}")
                        print(f"---")
                        print(raw_res)
                        print(f"{'='*60}\n")
                        
                        # clean_res = clean_response(raw_res)
                        clean_res = raw_res
                        
                        print(f"\n{'='*60}")
                        print(f"CLEANED RESPONSE (length: {len(clean_res)} chars):")
                        print(f"First 50 chars (repr): {repr(clean_res[:50])}")
                        print(f"---")
                        print(clean_res)
                        print(f"{'='*60}\n")

                        return clean_res
                    else:
                        raise RuntimeError(f"Empty response from LLM.")

            raise RuntimeError(f"Max tool iterations ({self.max_tool_iterations}) reached")

        except Exception as e:
            raise RuntimeError(f"Failed to generate configuration: {str(e)}")

    async def close(self):
        await self.web_search.close()


class LLMGenerator:
    def __init__(self):
        self.inference_type: Literal["api", "native"] = CONFIG.INFERENCE_TYPE
        self.client = None

        if self.inference_type == "api":
            self.client = LLMGeneratorAPI()
        else:
            self.client = LLMGeneratorNative()


    async def generate_nix_config(self, prompt: str):
        if not self.client:
            raise RuntimeError(f"LLM not initialized. Initialize it first.")
        return await self.client.generate_nix_config(prompt)


    async def close(self):
        if hasattr(self.client, 'close'):
            await self.client.close()
