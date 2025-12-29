import getpass
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain_community.agent_toolkits.load_tools import load_tools
from langgraph.checkpoint.memory import InMemorySaver
import os

memory = InMemorySaver()

if "ANTHROPIC_API_KEY" not in os.environ:
    os.environ["ANTHROPIC_API_KEY"] = getpass.getpass("Enter your Anthropic API key: ")

model = ChatAnthropic(
    model="claude-haiku-4-5-20251001",
    # temperature=,
    # max_tokens=,
    # timeout=,
    # max_retries=,
    # ...
)

#messages = [
#    (
#        "system",
#        "You are a helpful translator. Translate the user sentence to French.",
#    ),
#    (
#        "human",
#        "I love programming.",
#    ),
#]
#response = model.invoke(messages)
#print(response.text)

tools = load_tools(["arxiv"])
agent = create_agent(model=model,
        tools=tools,
        system_prompt="You are a helpful assistant",
        checkpointer=memory)
result = agent.invoke({"messages": [{"role":"user","content":"please use arxiv tool find paper 'Attention is all you need'"}]},
                       config={"configurable": {"thread_id": "user_1"}})
print(result["messages"][-1].content)