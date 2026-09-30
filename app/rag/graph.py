"""Fluxo do /ask como um grafo do LangGraph: recuperar → gerar → formatar (ou recusar)."""

import logging
from typing import Protocol, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from app.rag.citations import DISCLAIMER, Source, has_valid_citation, render_answer
from app.rag.generate import GenerationResult, Generator

log = logging.getLogger(__name__)

DECLINE_TEXT = "O canal não tratou desse assunto nos vídeos analisados."


class Retriever(Protocol):
    def invoke(self, input: str) -> list[Document]: ...


class AskResponse(BaseModel):
    answer: str
    covered: bool
    sources: list[Source]
    disclaimer: str


class AskState(TypedDict, total=False):
    question: str
    documents: list[Document]
    result: GenerationResult
    response: AskResponse


def build_graph(retriever: Retriever, generator: Generator) -> CompiledStateGraph:
    def retrieve(state: AskState) -> AskState:
        return {"documents": retriever.invoke(state["question"])}

    def generate(state: AskState) -> AskState:
        return {"result": generator(state["question"], state["documents"])}

    def format_answer(state: AskState) -> AskState:
        answer, sources = render_answer(state["result"].answer, state["documents"])
        response = AskResponse(answer=answer, covered=True, sources=sources, disclaimer=DISCLAIMER)
        return {"response": response}

    def decline(state: AskState) -> AskState:
        response = AskResponse(
            answer=DECLINE_TEXT, covered=False, sources=[], disclaimer=DISCLAIMER
        )
        return {"response": response}

    def after_retrieve(state: AskState) -> str:
        return "generate" if state["documents"] else "decline"

    def after_generate(state: AskState) -> str:
        # A regra de "nada de inventar" fica no código: sem cobertura ou sem citação válida,
        # a resposta é a recusa fixa, não o texto do modelo.
        result = state["result"]
        if not result.covered:
            return "decline"
        if not has_valid_citation(result.answer, len(state["documents"])):
            log.warning("Resposta sem citação válida; usando a recusa: %r", result.answer[:200])
            return "decline"
        return "format_answer"

    graph = StateGraph(AskState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("format_answer", format_answer)
    graph.add_node("decline", decline)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", after_retrieve, ["generate", "decline"])
    graph.add_conditional_edges("generate", after_generate, ["format_answer", "decline"])
    graph.add_edge("format_answer", END)
    graph.add_edge("decline", END)
    return graph.compile()


def ask(graph: CompiledStateGraph, question: str) -> AskResponse:
    return graph.invoke({"question": question})["response"]
