import asyncio
from jaraxxus.config import load_config
from jaraxxus.tools.mcp_bridge import build_tool_registry
from jaraxxus.agent.graph import build_graph
from jaraxxus.agent.state import make_initial_state
from langchain_openai import ChatOpenAI

async def main():
    config = load_config("config.json")
    profile = config.models["orchestrator"]
    llm = ChatOpenAI(base_url=profile.url, api_key=profile.api_key, model=profile.model, max_tokens=4096)
    gen_profile = config.models["generator"]
    llm_gen = ChatOpenAI(base_url=gen_profile.url, api_key=gen_profile.api_key, model=gen_profile.model, max_tokens=4096)
    
    tools = await build_tool_registry(use_mcp=False)
    graph = build_graph(llm=llm, tools=tools, config=config, llm_generator=llm_gen)
    
    state = make_initial_state("What is my cat doing? I'm not home right now.")
    
    try:
        final_state = await graph.ainvoke(state, {"recursion_limit": 15})
        print("\n=== FINAL STATE ===")
        print(final_state.get("current_plan"))
    except Exception as e:
        print("\n=== ERROR ===")
        print(e)
        
if __name__ == "__main__":
    asyncio.run(main())
