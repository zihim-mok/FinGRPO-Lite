"""Tests for the restricted FinQA program interpreter."""
import pytest
from decimal import Decimal

from src.finqa_program import execute_program, mutate


def test_gold_program_executes():
    r = execute_program(["subtract(13150, 3111)", "divide(#0, 13150)"])
    assert r.status == "ok"
    assert abs(r.value - Decimal("0.76342")) < Decimal("0.001")


def test_add_and_multiply():
    r = execute_program(["add(2, 3)", "multiply(#0, 4)"])
    assert r.status == "ok" and r.value == Decimal("20")


def test_exp_small_integer():
    r = execute_program(["exp(2, 8)"])
    assert r.status == "ok" and r.value == Decimal("256")


def test_exp_restricted():
    r = execute_program(["exp(2, 1000)"])
    assert r.status == "unsupported"


def test_division_by_zero():
    r = execute_program(["divide(1, 0)"])
    assert r.status == "division_by_zero"


def test_invalid_reference():
    r = execute_program(["add(#5, 1)"])
    assert r.status == "invalid_operand"


def test_unsupported_table_op():
    r = execute_program(["table_sum(table_col(0, 1))"])
    assert r.status == "unsupported"


def test_non_finite_rejected():
    r = execute_program(["divide(0, 0)"])
    assert r.status == "division_by_zero"


def test_malformed():
    assert execute_program("not a list").status == "unsupported"
    assert execute_program(None).status == "malformed"
    assert execute_program(["add(1)"]).status == "malformed"


def test_m1_swap_subtract():
    out = mutate(["subtract(100, 30)"], "M1")
    assert out == ["subtract(30, 100)"]
    assert execute_program(out).value == Decimal("-70")


def test_m2_invert_divide():
    out = mutate(["divide(10, 4)"], "M2")
    assert execute_program(out).value == Decimal("0.4")


def test_m3_growth_denominator_swap():
    prog = ["subtract(150, 120)", "divide(#0, 120)"]
    out = mutate(prog, "M3")
    assert out == ["subtract(150, 120)", "divide(#0, 150)"]
    assert execute_program(out).status == "ok"


def test_m4_flip_add_subtract():
    out = mutate(["add(5, 3)"], "M4")
    assert execute_program(out).value == Decimal("2")


def test_mutation_not_applicable():
    assert mutate(["add(1, 2)"], "M2") is None
    assert mutate(["divide(1, 2)"], "M1") is None
