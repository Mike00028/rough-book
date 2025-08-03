# --- New Tool: Fetch Users ---

# Import necessary libraries
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from typing import AsyncGenerator, Any
import json
import asyncio
import httpx
import uvicorn
import uuid
from collections import defaultdict
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage

# --- Tools ---
@tool
async def fetch_users_tool() -> str:
    """
    Fetches user data from the Fake Store API (users endpoint).
    Returns the JSON response as a string.
    """
    async with httpx.AsyncClient(timeout=None) as client:
        try:
            response = await client.get("https://fakestoreapi.in/api/users")
            response.raise_for_status()
            users = response.json()
            return json.dumps(users)
        except httpx.RequestError as e:
            return f"Error: An error occurred while requesting users: {e}"
@tool
async def get_response(query: str) -> str:
    """
    Returns a conversational response for queries that do not require other tools.
    This tool should be used for greetings, simple questions, and general conversation.
    """
    llm = ChatOllama(
        model="llama3.2",
        base_url="http://localhost:11434",
        temperature=0.7,
    )
    # Use a prompt to guide the LLM to generate a good conversational response
    prompt = f"The user said: '{query}'. Provide a friendly, conversational response that acknowledges their message but does not perform any calculations or data fetching. Keep it concise."
    response = await llm.ainvoke(prompt)
    return response.content

@tool
async def delayed_add(a: int, b: int) -> int:
    """Adds two integers after a 3-second delay."""
    await asyncio.sleep(3) # Simulates a delay
    result = a + b
    return result

@tool
async def delayed_multiply(a: int, b: int) -> int:
    """Multiplies two integers after a 5-second delay."""
    await asyncio.sleep(5) # Simulates a delay
    result = a * b
    return result

@tool
async def fetch_products_tool() -> str:
    """
    Fetches product data from the Fake Store API.
    Returns a string summary of the fetched data.
    """
    async with httpx.AsyncClient(timeout=None) as client:
        try:
            response = await client.get("https://fakestoreapi.com/products")
            response.raise_for_status()
            products = response.json()
            
            # New logic to handle large results
            if len(products) > 5:
                structured_response = {
                    "products": products[:5],  # First 5 products
                    "totalResults": len(products),
                    "allProducts": products
                }
                return json.dumps(structured_response)
            
            return json.dumps(products)
        except httpx.RequestError as e:
            return f"Error: An error occurred while requesting products: {e}"


# --- Create the Checkpointer ---
checkpointer = InMemorySaver()

# --- Create and Compile the LangGraph Agent with the Checkpointer ---
llm = ChatOllama(
    model="llama3.2",
    base_url="http://localhost:11434",
    temperature=0.0,
)
all_tools = [get_response, delayed_add, delayed_multiply, fetch_products_tool, fetch_users_tool]
app_agent = create_react_agent(llm, all_tools, checkpointer=checkpointer)

# --- FastAPI App Setup ---
fastapi_app = FastAPI()

# Add CORS middleware to allow the front-end to connect
fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Helper function to safely parse tool output
def parse_tool_output(output_raw: Any) -> Any:
    """Safely extracts and parses tool output."""
    output_str = str(output_raw.content) if hasattr(output_raw, 'content') else str(output_raw)
    
    # Check if the string is a valid JSON before parsing
    if isinstance(output_str, str):
        try:
            parsed_output = json.loads(output_str)
            if isinstance(parsed_output, (list, dict)):
                return parsed_output
        except json.JSONDecodeError:
            pass
    return output_str


@fastapi_app.post("/chat")
async def chat(request: Request) -> StreamingResponse:
    """Endpoint for the chat interface with streaming."""
    data = await request.json()
    user_message = data.get("message", "")
    session_id = data.get("session_id", str(uuid.uuid4()))

    messages = [HumanMessage(content=user_message)]

    async def event_generator() -> AsyncGenerator[str, None]:
        """Async generator to stream events from the LangGraph agent."""
        config = {"configurable": {"thread_id": session_id}}
        
        tool_outputs = {}
        
        try:
            async for event in app_agent.astream_events(
                {"messages": messages},
                config=config,
                version="v1"
            ):
                kind = event["event"]
                
                if kind == "on_chat_model_stream":
                    content = event["data"]["chunk"].content
                    if content:
                        yield f"data: {json.dumps({'type': 'llm_chunk', 'content': content})}\n\n"
                        
                elif kind == "on_tool_start":
                    tool_name = event["name"]
                    tool_input = event["data"]["input"]
                    yield f"data: {json.dumps({'type': 'tool_start', 'tool_name': tool_name, 'content': f'Agent has decided to call tool `{tool_name}` with parameters: {json.dumps(tool_input)}...'})}\n\n"
                
                elif kind == "on_tool_end":
                    tool_name = event["name"]
                    tool_output_raw = event["data"]["output"]
                    
                    # Use the new helper function to safely parse the output
                    tool_output = parse_tool_output(tool_output_raw)
                    tool_output_str = json.dumps(tool_output) if isinstance(tool_output, (list, dict)) else tool_output
                    
                    yield f"data: {json.dumps({'type': 'tool_end', 'tool_name': tool_name, 'output': tool_output_str, 'content': f'Execution of `{tool_name}` has finished. Agent is now processing the output...'})}\n\n"
                    
                    # Store the parsed output for the final result
                    tool_outputs[tool_name] = tool_output

                # The 'on_end' event marks the end of a full turn
                if kind == "on_end":
                    state = event["data"]["output"]
                    final_message = state['messages'][-1]
                    final_content = final_message.content if hasattr(final_message, 'content') else ""
                    
                    final_result = {"answer": final_content}
                    
                    # Dynamically check for structured output from ALL tool outputs
                    for tool_name, output in tool_outputs.items():
                        if isinstance(output, (list, dict)):
                            # Use a mapping to provide specific frontend-friendly keys
                            # This is a compromise to support the existing UI
                            key_mapping = {
                                "fetch_products_tool": "products",
                                "analyze_products_tool": "chartData"
                            }
                            key = key_mapping.get(tool_name, tool_name)
                            final_result[key] = output
                    
                    # Send the final 'end' event with the collected data
                    end_event = {
                        "type": "end",
                        "last_result": final_result
                    }
                    yield f"data: {json.dumps(end_event)}\n\n"
                    break
        
        except Exception as e:
            # Catch the error and send a clean error message to the frontend
            yield f"data: {json.dumps({'type': 'error', 'content': f'An error occurred: {str(e)}'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")



if __name__ == "__main__":
    uvicorn.run("main:fastapi_app", host="0.0.0.0", port=8000, reload=True)
