# Software Testing Practices

Software testing is the activity of checking that a program behaves as intended. Tests cannot prove that code is free of bugs, but they find many problems early, when they are cheap to fix, and they give developers confidence to change code without breaking it.

## Levels of testing

**Unit tests** check small pieces of code, such as a single function, in isolation. They run in milliseconds and should make up the largest share of a test suite.

**Integration tests** check that several components work together, for example that a service stores data correctly in a real database.

**End-to-end tests** exercise the whole system as a user would, perhaps by driving a browser. They give the most realistic evidence but are slower and more fragile.

The balance among these is often drawn as a **test pyramid**, with many unit tests at the base and fewer end-to-end tests at the top.

## Anatomy of a good test

A common structure is **arrange, act, assert**. First set up the inputs, then call the code under test, then check the result.

```python
def test_discount_is_applied():
    cart = Cart(items=[Item("book", price=20.0)])      # arrange
    total = cart.total(discount_code="SAVE10")         # act
    assert total == 18.0                               # assert
```

Good tests are:

- **Fast**, so people run them often.
- **Deterministic**, giving the same result every time. Tests that fail randomly, called flaky tests, destroy trust.
- **Independent**, so that they can run in any order.
- **Readable**, with names that describe the behaviour, such as `test_empty_cart_has_zero_total`.

## Test doubles

To isolate code, tests replace real dependencies with substitutes. A **stub** returns fixed answers, a **fake** is a simplified working version such as an in-memory database, and a **mock** records how it was called so that a test can check the interaction. Overusing mocks can tie tests to implementation details, making refactoring harder.

## Test-driven development

In test-driven development, or TDD, a developer writes a failing test first, writes the simplest code to make it pass, then refactors. The cycle is often summarised as red, green, refactor. Supporters say it improves design and keeps code testable; critics note that it does not suit every task. Many teams use it selectively.

## Coverage and its limits

**Code coverage** measures the share of lines or branches executed by tests. Low coverage shows risk, but high coverage does not prove quality, because a test can run code without checking its results. Mutation testing, which makes small changes to the code and checks whether tests fail, gives a stronger signal.

## Other kinds of tests

- **Property-based tests** generate many random inputs and check that general rules always hold.
- **Regression tests** reproduce a fixed bug so that it cannot return unnoticed.
- **Performance and load tests** measure speed and capacity.
- **Security tests** probe for vulnerabilities.

## Automation

Tests are most useful when they run automatically. **Continuous integration** systems build the project and run the test suite for every change, blocking changes that fail. A healthy team treats a failing test as something to investigate at once.
