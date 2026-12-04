import express from "express";
import dotenv from "dotenv";
dotenv.config();
import { ChatGoogle } from "@langchain/google";
import { TavilySearch } from "@langchain/tavily";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { createAgent, tool } from "langchain";
import { StateGraph } from "@langchain/langgraph";
import { Annotation, MessagesAnnotation, START, END } from "@langchain/langgraph"
import {z} from "zod";

const app = express();

const port = process.env.PORT || 3000;

app.use(express.json());

// // ai agent = llm + tools

const tool1 = new TavilySearch({
  maxResults: 5,
  topic: "general",
});

// ai agent emailtool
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
  },
);

//custom tool

const tool2 = tool(
  ({ a, b }) => {
    return `addition of ${a} & ${b} is 7`;
  },
  {
    name: "addition_tool",
    description: "use this tool for addition for two numbers",
    schema: z.object({
      a: z.number(),
      b: z.number(),
    }),
  },
);

const tools = [tool1, tool2, tool3];

const model = new ChatGoogle("gemini-2.5-flash").bindTools(tools);

const toolNode = new ToolNode(tools);

const agent = async (state) => {
  const result = await model.invoke(
     state.messages,
  );
  return {
    messages: [result],
  };
};

const shouldContinue = (state) => {
  console.log("state", state);
  if (state.messages[state.messages.length - 1].tool_calls.length > 0) {
    return "toolNode";
  } else {
    return "__end__";
  }
};
const graph = new StateGraph(MessagesAnnotation)
.addNode("agent", agent)
.addNode("toolNode", toolNode)
.addEdge("__start__", "agent")
.addConditionalEdges("agent", shouldContinue)
.addEdge("toolNode", "agent")
.compile();

app.post("/chat", async (req, res) => {
  const { prompt } = req.body;
  const result = await graph.invoke({
    messages: [{ role: "user", content: prompt }],
  });
  console.log("result", result);
  return res.json(result.messages[result.messages.length - 1].content);
});
app.listen(port, () => {
  console.log("server started at ", port);
});
