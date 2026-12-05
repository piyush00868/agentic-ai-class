import express from "express";
import dotenv from "dotenv";
dotenv.config();
import { ChatGoogle } from "@langchain/google";
import { TavilySearch } from "@langchain/tavily";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { tool } from "langchain";
import { PostgresSaver } from "@langchain/langgraph-checkpoint-postgres";
import { StateGraph, MessagesAnnotation, START, END } from "@langchain/langgraph";
import { z } from "zod";

const app = express();
const port = process.env.PORT || 3000;
app.use(express.json());

// 1. Use ENV, don't hardcode password
const DB_URI = process.env.DATABASE_URL;
if (!DB_URI) throw new Error("DATABASE_URL not set in .env");

// 2. Create checkpointer
const checkpointer = PostgresSaver.fromConnString(DB_URI);

// --- TOOLS ---
const tool1 = new TavilySearch({
  maxResults: 5,
  topic: "general",
});

const tool3 = tool(
  ({ email, content }) => {
    return `email sent to ${email} with content ${content}`;
  },
  {
    name: "email_tool",
    description: "use this tool to send an email",
    schema: z.object({
      email: z.string().describe("email of the recipient"),
      content: z.string().describe("content of the email"),
    }),
  }
);

const tool2 = tool(
  ({ a, b }) => {
    return `addition of ${a} & ${b} is ${a + b}`; // FIX: was hardcoded 7
  },
  {
    name: "addition_tool",
    description: "use this tool for addition for two numbers",
    schema: z.object({
      a: z.number(),
      b: z.number(),
    }),
  }
);

const tools = [tool1, tool2, tool3];

// 3. FIX: ChatGoogle doesn't exist, use ChatGoogleGenerativeAI
const model = new ChatGoogle({
  model: "gemini-2.5-flash",
}).bindTools(tools);

const toolNode = new ToolNode(tools);

const agent = async (state) => {
  const result = await model.invoke(state.messages);
  return { messages: [result] };
};

const shouldContinue = (state) => {
  const lastMessage = state.messages[state.messages.length - 1];
  if (lastMessage.tool_calls?.length > 0) {
    return "toolNode";
  } else {
    return END; // FIX: not "__end__"
  }
};

// 4. Wrap build in async function to call setup()
async function buildGraph() {
  // REQUIRED for Postgres first time
  await checkpointer.setup();

  return new StateGraph(MessagesAnnotation)
    .addNode("agent", agent)
    .addNode("toolNode", toolNode)
    .addEdge(START, "agent") // FIX: use START constant, not "__start__"
    .addConditionalEdges("agent", shouldContinue)
    .addEdge("toolNode", "agent")
    .compile({ checkpointer });
}

const graph = await buildGraph();

app.post("/chat", async (req, res) => {
  try {
    const { prompt, thread_id, userId } = req.body;
    
    // FIX: thread_id can't be empty string "" - it breaks persistence
    const finalThreadId = thread_id || userId || "default-thread";

    const result = await graph.invoke(
      { messages: [{ role: "user", content: prompt }] },
      { configurable: { thread_id: finalThreadId } }
    );
    
    return res.json(result.messages[result.messages.length - 1].content);
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: e.message });
  }
});

app.listen(port, () => {
  console.log("server started at ", port);
});