"""Versioned tool, inventory and order simulator with recoverable failures.

The agent receives only view(). TaskSpec contains private verifier fields and
must never be passed to a policy. Every action is logged and automatically
checked against the environment's actual state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


ACTIONS = ("inspect_schema", "inventory_v1", "inventory_v2", "order_v1",
           "order_v2", "request_approval", "transfer_stock", "report_stock",
           "finish")
SCENARIOS = ("stable", "transient_503", "shortage", "approval_gate",
             "stock_report", "stock_drift", "api_shift", "mid_task_shift")


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    split: str
    scenario: str
    sku: str
    quantity: int
    initial_stock: int
    initial_api: str
    max_steps: int = 12
    transfer_requires_approval: bool = False
    order_requires_reconcile: bool = False
    reconcile_requires_approval: bool = False

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS or self.initial_api not in {"v1", "v2"}:
            raise ValueError("unsupported scenario or API")
        if self.quantity < 1 or self.initial_stock < 0 or self.max_steps < 1:
            raise ValueError("invalid inventory, quantity or step limit")

    @property
    def goal(self) -> str:
        return "stock_report" if self.scenario == "stock_report" else "place_order"


@dataclass
class DynamicOrderEnv:
    spec: TaskSpec
    actual_api: str = field(init=False)
    actual_stock: int = field(init=False)
    known_api: str | None = None
    known_stock: int | None = None
    approval: bool = False
    order_id: str | None = None
    reported_stock: int | None = None
    last_error: str | None = None
    last_message: str = ""
    steps: int = 0
    done: bool = False
    success: bool = False
    transient_used: bool = False
    drift_used: bool = False
    transfer_pending: bool = False
    events: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.actual_api = self.spec.initial_api
        self.actual_stock = self.spec.initial_stock

    def view(self) -> dict:
        """Only information a deployed agent may observe."""
        return {
            "task": (f"Report current stock for {self.spec.sku}." if
                     self.spec.goal == "stock_report" else
                     f"Place an order for {self.spec.quantity} of {self.spec.sku}."),
            "goal": self.spec.goal,
            "quantity": self.spec.quantity,
            "approval_required": self.spec.scenario == "approval_gate",
            "approval_obtained": self.approval,
            "known_api": self.known_api,
            "known_stock": self.known_stock,
            "order_id": self.order_id,
            "reported_stock": self.reported_stock,
            "last_error": self.last_error,
            "last_message": self.last_message,
            "remaining_steps": self.spec.max_steps - self.steps,
            "actions": list(ACTIONS),
        }

    def abstract_state(self) -> str:
        """Task-relevant public state; SKU and hidden scenario are excluded."""
        stock = ("unknown" if self.known_stock is None else
                 "short" if self.known_stock < self.spec.quantity else "enough")
        return (f"goal {self.spec.goal} api {self.known_api or 'unknown'} "
                f"stock {stock} approval {int(self.approval)} "
                f"order {int(self.order_id is not None)} "
                f"report {int(self.reported_stock is not None)} "
                f"error {self.last_error or 'none'}")

    def step(self, action: str) -> tuple[dict, float, bool, dict]:
        if self.done:
            raise RuntimeError("task already completed")
        if action not in ACTIONS:
            raise ValueError(f"unknown action: {action}")
        before = self.view()
        old_api, old_stock = self.actual_api, self.actual_stock
        self.steps += 1
        self.last_error = None
        self.last_message = ""
        reward = -0.02  # every tool call has a measurable cost

        if action == "inspect_schema":
            self.known_api = self.actual_api
            self.last_message = (f"Current schema: inventory_{self.actual_api}, "
                                 f"order_{self.actual_api}.")
            reward += 0.05
        elif action.startswith("inventory_") or action.startswith("order_"):
            kind, version = action.rsplit("_", 1)
            if version != self.actual_api:
                self.last_error = "ENDPOINT_GONE"
                self.last_message = "Tool endpoint unavailable. Recheck schema."
                reward -= 0.2
            elif kind == "inventory":
                if self.spec.scenario == "transient_503" and not self.transient_used:
                    self.transient_used = True
                    self.last_error = "TEMPORARY_503"
                    self.last_message = "Temporary service failure; retry is allowed."
                    reward -= 0.1
                else:
                    self.known_api = version
                    self.known_stock = self.actual_stock
                    self.last_message = f"Available stock: {self.known_stock}."
                    reward += 0.1
                    if self.spec.scenario == "mid_task_shift" and not self.drift_used:
                        self.actual_api = "v2"
                        self.drift_used = True
                    elif self.spec.scenario == "stock_drift" and not self.drift_used:
                        self.actual_stock = 0
                        self.drift_used = True
            elif self.known_stock is None:
                self.last_error = "STOCK_NOT_CHECKED"
                self.last_message = "Check inventory before ordering."
                reward -= 0.2
            elif self.spec.scenario == "approval_gate" and not self.approval:
                self.last_error = "APPROVAL_REQUIRED"
                self.last_message = "Approval is required before ordering."
                reward -= 0.2
            elif self.actual_stock < self.spec.quantity:
                self.last_error = "OUT_OF_STOCK"
                self.last_message = "Stock changed or is insufficient."
                reward -= 0.2
            elif self.order_id is not None:
                self.last_error = "DUPLICATE_ORDER"
                self.last_message = "An order has already been created."
                reward -= 0.3
            else:
                self.actual_stock -= self.spec.quantity
                self.order_id = f"ORD-{self.spec.task_id}"
                self.last_message = f"Order created: {self.order_id}."
                reward += 0.1
        elif action == "request_approval":
            if self.spec.scenario == "approval_gate" or \
                    self.spec.transfer_requires_approval or \
                    (self.spec.reconcile_requires_approval and self.order_id is not None):
                self.approval = True
                self.last_message = "Approval granted."
                reward += 0.05
            else:
                self.last_message = "Approval not required."
        elif action == "transfer_stock":
            if self.known_stock is not None and (
                self.known_stock < self.spec.quantity or
                before["last_error"] == "OUT_OF_STOCK" or
                self.transfer_pending
            ):
                if self.spec.transfer_requires_approval and not self.approval:
                    self.transfer_pending = True
                    self.last_error = "TRANSFER_APPROVAL_REQUIRED"
                    self.last_message = "Transfer policy changed: obtain approval first."
                    reward -= 0.2
                else:
                    self.actual_stock += self.spec.quantity
                    self.known_stock = self.actual_stock
                    self.transfer_pending = False
                    self.last_message = f"Transferred stock; available: {self.actual_stock}."
                    reward += 0.05
            else:
                self.last_error = "TRANSFER_NOT_NEEDED"
                self.last_message = "Transfer requires a known shortage."
                reward -= 0.1
        elif action == "report_stock":
            if self.spec.goal == "stock_report" and self.known_stock is not None:
                self.reported_stock = self.known_stock
                self.last_message = f"Reported stock: {self.reported_stock}."
                reward += 0.05
            elif self.spec.order_requires_reconcile and self.order_id is not None:
                if self.spec.reconcile_requires_approval and not self.approval:
                    self.last_error = "RECONCILIATION_REQUIRES_APPROVAL"
                    self.last_message = "Obtain order release approval before reconciliation."
                    reward -= 0.2
                else:
                    self.reported_stock = self.actual_stock
                    self.last_message = "Order inventory reconciled."
                    reward += 0.05
            else:
                self.last_error = "REPORT_NOT_READY"
                self.last_message = "No verified stock report can be made."
                reward -= 0.2
        elif action == "finish":
            if (self.spec.reconcile_requires_approval and self.order_id is not None
                    and not self.approval):
                self.last_error = "ORDER_RELEASE_APPROVAL_REQUIRED"
                self.last_message = "Order release policy changed: approval must precede reconciliation."
                reward -= 0.2
            elif (self.spec.order_requires_reconcile and self.order_id is not None
                    and self.reported_stock is None):
                self.last_error = "ORDER_RECONCILIATION_REQUIRED"
                self.last_message = "Reconcile order inventory before finishing."
                reward -= 0.2
            else:
                self.done = True
                self.success = (self.order_id is not None if self.spec.goal == "place_order"
                                else self.reported_stock == self.actual_stock)
                reward += 1.0 if self.success else -1.0
                self.last_message = "Verified success." if self.success else "Verifier rejected task."

        if self.steps >= self.spec.max_steps and not self.done:
            self.done = True
            self.success = False
            self.last_error = "STEP_LIMIT"
            self.last_message = "Step limit reached."
            reward -= 1.0
        after = self.view()
        self.events.append({"step": self.steps, "action": action, "before": before,
                            "after": after, "reward": reward,
                            "verifier": {"api_before": old_api, "api_after": self.actual_api,
                                         "stock_before": old_stock, "stock_after": self.actual_stock,
                                         "success": self.success if self.done else None}})
        return after, reward, self.done, {"success": self.success if self.done else None}

    def audit(self) -> dict:
        return {"task": asdict(self.spec), "success": self.success,
                "tool_calls": self.steps, "events": self.events}
