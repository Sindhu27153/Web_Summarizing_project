import requests
from bs4 import BeautifulSoup
import asyncio

from google.adk.agents import LlmAgent, SequentialAgent


# --- Tool Function: Fetch the webpage ---
def get_page_contents(url: str) -> dict:
    """
    Fetches raw webpage text from the URL.
    """
    response = requests.get(url, timeout=10)
    soup = BeautifulSoup(response.text, "html.parser")
    return {"raw_page_text": soup.get_text(separator="\n")}

# --- Clean Page Agent ---
clean_agent = LlmAgent(
    name="CleanPageAgent",
    model="gemini-2.0-flash",
    instruction="""
Clean the following text by removing ads, boilerplate, navigation menus.
Return only the main article content.

Raw Text:
{raw_page_text}
""",
    description="Cleans webpage text.",
    tools=[],  # no extra tools needed
    output_key="clean_page_text"
)

# --- Summarize Page Agent ---
summarize_agent = LlmAgent(
    name="SummarizePageAgent",
    model="gemini-2.0-flash",
    instruction="""
Summarize the following content into 5 concise bullet points.

Content:
{clean_page_text}
""",
    description="Generates a short summary.",
    tools=[],  # no extra tools
    output_key="page_summary"
)

# --- Orchestrate Pipeline ---
root_agent = SequentialAgent(
    name="WebSummarizationPipeline",
    sub_agents=[
        LlmAgent(
            name="FetcherAgent",
            model="gemini-2.0-flash",
            instruction="Call the get_page_contents tool with the URL.",
            tools=[get_page_contents],
            output_key="raw_page_text"
        ),
        clean_agent,
        summarize_agent
    ],
    description="Fetches, cleans, and summarizes a webpage."
)

# --- Run in Terminal ---
async def main():
    url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
    result = None
    async for step in root_agent.run_async({"url": url}):
        result = step
    print("\n--- Summary ---\n")
    print(result["page_summary"])

if __name__ == "__main__":
    asyncio.run(main())
