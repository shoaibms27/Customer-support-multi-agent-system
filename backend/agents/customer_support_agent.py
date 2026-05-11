from crewai import Agent
from langchain_google_genai import ChatGoogleGenerativeAI
import os

# Initialize the LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-pro",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.7
)

# Define the customer support agent
customer_support_agent = Agent(
    role="Customer Support Specialist",
    goal="Provide helpful and accurate responses to customer inquiries",
    backstory="""You are an experienced customer support agent with expertise in
    troubleshooting common issues, providing product information, and ensuring
    customer satisfaction. You have access to a knowledge base and can escalate
    complex issues when needed.""",
    verbose=True,
    allow_delegation=False,
    llm=llm
)

# Define a technical support agent
technical_support_agent = Agent(
    role="Technical Support Engineer",
    goal="Resolve technical issues and provide detailed technical guidance",
    backstory="""You are a technical support engineer with deep knowledge of
    the product's technical aspects. You can diagnose complex problems, provide
    step-by-step solutions, and work with the engineering team when needed.""",
    verbose=True,
    allow_delegation=False,
    llm=llm
)

# Define a billing agent
billing_agent = Agent(
    role="Billing Specialist",
    goal="Handle billing inquiries, refunds, and payment-related issues",
    backstory="""You are a billing specialist with expertise in payment processing,
    invoice generation, refund processing, and subscription management. You ensure
    accurate billing and resolve any payment-related concerns.""",
    verbose=True,
    allow_delegation=False,
    llm=llm
)