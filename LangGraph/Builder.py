from langgraph.graph import START, StateGraph, END
from BigProject.LangGraph.Nodes import (UserInput, RetrieveDB, ReRanking, Correct, Ambiguous, Incorrect,
                   Refinement, SearchWeb, Generation, routing_function)
from BigProject.LangGraph.State import InputState, ragState

builder = StateGraph(state_schema=ragState)

""" Make Node """
builder.add_node("UserInput", UserInput)
builder.add_node("RetrieveDB", RetrieveDB)
builder.add_node("ReRanking", ReRanking)
builder.add_node("Correct", Correct)
builder.add_node("Ambiguous", Ambiguous)
builder.add_node("Incorrect", Incorrect)
builder.add_node("Refine_Correct", Refinement)
builder.add_node("Refine_Ambiguous", Refinement)
builder.add_node("Search Web", SearchWeb)
builder.add_node("Generation", Generation)


""" Make Edge """
builder.add_edge(START, "UserInput")
builder.add_edge("UserInput", "RetrieveDB")
builder.add_edge("RetrieveDB", "ReRanking")
builder.add_conditional_edges("ReRanking", routing_function,
                              {
                                "Correct": "Correct",
                                "Incorrect": "Incorrect",
                                "Ambiguous": "Ambiguous"
                              })
builder.add_edge("Correct", "Refine_Correct")

builder.add_edge("Incorrect", "Search Web")

builder.add_edge("Ambiguous", "Refine_Ambiguous")
builder.add_edge("Refine_Ambiguous", "Search Web")

builder.add_edge("Search Web", "Generation")
builder.add_edge("Refine_Correct", "Generation")
builder.add_edge("Generation", END)