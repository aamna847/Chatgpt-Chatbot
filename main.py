# Zaroori libraries import ki ja rahi hain
import os
from dotenv import load_dotenv  # .env file se variables load karne ke liye
from typing import cast         # type casting ke liye
import chainlit as cl          # Chainlit framework
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel  # Agents ke components
from agents.run import RunConfig  # Agent ka configuration

# .env file se environment variables load karna
load_dotenv()

# Gemini API key ko environment se lena
gemini_api_key = os.getenv("GEMINI_API_KEY")

# Agar key nahi milti to error throw karo
if not gemini_api_key:
    raise ValueError("Please ensure that you have a key in your .env file.")

# Jab chat start hoti hai, ye function chalaya jata hai
@cl.on_chat_start
async def start():
    # External Gemini model client banaya ja raha hai
    external_client = AsyncOpenAI(
        api_key=gemini_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )

    # Model ko define kiya ja raha hai
    model = OpenAIChatCompletionsModel(
        model="gemini-2.0-flash",
        openai_client=external_client
    )

    # Configuration set ki ja rahi hai
    config = RunConfig(
        model=model,
        model_provider=external_client,
        tracing_disabled=True
    )

    # User session main chat history aur config store karna
    cl.user_session.set("chat history", [])
    cl.user_session.set("config", config)

    # Agent banaya ja raha hai
    agent: Agent = Agent(
        name="Assistant",
        instructions="You are a helpful assistant",
        model=model
    )
    cl.user_session.set("agent", agent)

    # User ko welcome message bhejna
    await cl.Message(content="Welcome to the panaversity AI Assistant! How can I help you today?").send()

# Jab user koi message bhejta hai to ye function call hota hai
@cl.on_message
async def main(message: cl.Message):
    # Placeholder message show karna ("Thinking...")
    msg = cl.Message("Thinking...")
    await msg.send()

    # Session se agent aur config ko wapas lena
    agent: Agent = cast(Agent, cl.user_session.get("agent"))
    config: RunConfig = cast(RunConfig, cl.user_session.get("config"))

    # Chat history lena ya agar na ho to empty list banana
    history = cl.user_session.get("chat history") or []

    # User ka message history main add karna
    history.append({"role": "user", "content": message.content})

    try:
        # Debug print - console main dikhaane ke liye
        print("\n[CALLING_AGENT_WITH_CONTEXT]\n", history, "\n")

        # Agent ko run karna with user input and config
        result = Runner.run_sync(
            starting_agent=agent,
            input=history,
            run_config=config,
        )

        # Final response extract karna
        response_content = result.final_output

        # Placeholder message update karna with actual response
        msg.content = response_content
        await msg.update()

        # Chat history ko update karna with latest conversation
        cl.user_session.set("chat history", result.to_input_list())

        # Console main user aur assistant ka message print karna
        print(f"User: {message.content}")
        print(f"Assistant: {response_content}")

    except Exception as e:
        # Agar koi error aata hai to error message bhejna
        msg.content = f"Error: {str(e)}"
        await msg.update()
        print(f"Error: {str(e)}")
