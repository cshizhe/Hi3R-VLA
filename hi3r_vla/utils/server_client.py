from dataclasses import dataclass
import traceback
from typing import Any, Callable

import msgpack
import msgpack_numpy
msgpack_numpy.patch()

from easydict import EasyDict

import zmq


class MsgSerializer:
    @staticmethod
    def to_bytes(data: Any) -> bytes:
        return msgpack.packb(data)

    @staticmethod
    def from_bytes(data: bytes) -> Any:
        return msgpack.unpackb(data)


@dataclass
class EndpointHandler:
    handler: Callable
    requires_input: bool = True


class PolicyServer:
    """
    An inference server that spin up a ZeroMQ socket and listen for incoming requests.
    Can add custom endpoints by calling `register_endpoint`.

    The socket binds in ``__init__`` so the port is held while the policy is still loading;
    attach the policy with ``set_policy`` before ``run``. Requests sent before ``run`` wait
    in the socket queue, and clients retry pings that time out meanwhile.
    """

    def __init__(self, host: str = "*", port: int = 5555, api_token: str = None):
        self.policy = None
        self.policy_init_error = None
        self.running = True
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind(f"tcp://{host}:{port}")
        self._endpoints: dict[str, EndpointHandler] = {}
        self.api_token = api_token

        # Register the ping endpoint by default
        self.register_endpoint("ping", self._handle_ping, requires_input=False)
        self.register_endpoint("kill", self._kill_server, requires_input=False)

    def set_policy(self, policy, policy_init_error: str | None = None):
        """Register the policy endpoints, or error replies when initialization failed."""
        self.policy = policy
        self.policy_init_error = policy_init_error
        if self.policy is None:
            self.register_endpoint("get_action", self._handle_policy_unavailable)
            self.register_endpoint("reset", self._handle_policy_unavailable)
            self.register_endpoint("info", self._handle_policy_unavailable, requires_input=False)
        else:
            self.register_endpoint("get_action", self.policy.get_action)
            self.register_endpoint("reset", self.policy.reset)
            if hasattr(self.policy, "info"):  # the checkpoint's training-time input settings (eval_contract.py)
                self.register_endpoint("info", self.policy.info, requires_input=False)

    def _kill_server(self):
        """
        Kill the server.
        """
        self.running = False

    def _handle_ping(self) -> dict:
        """
        Simple ping handler that returns a success message.
        """
        if self.policy is None or self.policy_init_error is not None:
            return {"error": self._policy_unavailable_message()}
        return {"status": "ok", "message": "Server is running"}

    def _policy_unavailable_message(self) -> str:
        error = self.policy_init_error or "Unknown policy initialization error"
        return f"Policy initialization failed:\n{error}"

    def _handle_policy_unavailable(self, **_: Any) -> dict:
        """Return the saved initialization error for policy endpoints."""
        return {"error": self._policy_unavailable_message()}

    def register_endpoint(self, name: str, handler: Callable, requires_input: bool = True):
        """
        Register a new endpoint to the server.

        Args:
            name: The name of the endpoint.
            handler: The handler function that will be called when the endpoint is hit.
            requires_input: Whether the handler requires input data.
        """
        self._endpoints[name] = EndpointHandler(handler, requires_input)

    def _validate_token(self, request: dict) -> bool:
        """
        Validate the API token in the request.
        """
        if self.api_token is None:
            return True  # No token required
        return request.get("api_token") == self.api_token

    def run(self):
        addr = self.socket.getsockopt_string(zmq.LAST_ENDPOINT)
        print(f"Server is ready and listening on {addr}")
        while self.running:
            try:
                message = self.socket.recv()
                request = MsgSerializer.from_bytes(message)

                # Validate token before processing request
                if not self._validate_token(request):
                    self.socket.send(
                        MsgSerializer.to_bytes({"error": "Unauthorized: Invalid API token"})
                    )
                    continue

                endpoint = request.get("endpoint", "get_action")

                if endpoint not in self._endpoints:
                    raise ValueError(f"Unknown endpoint: {endpoint}")

                handler = self._endpoints[endpoint]
                result = (
                    handler.handler(**request.get("data", {}))
                    if handler.requires_input
                    else handler.handler()
                )
                self.socket.send(MsgSerializer.to_bytes(result))
            except Exception:
                error_message = traceback.format_exc()
                print(f"Error while handling server request:\n{error_message}", flush=True)
                self.socket.send(MsgSerializer.to_bytes({"error": error_message}))


class PolicyClient:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 5555,
        timeout_ms: int = 15000,
        api_token: str = None,
        strict: bool = False,
    ):
        self.context = zmq.Context()
        self.host = host
        self.port = port
        self.timeout_ms = timeout_ms
        self.api_token = api_token
        self.strict = strict
        self._init_socket()

    def _init_socket(self):
        """Initialize or reinitialize the socket with current settings"""
        old_socket = getattr(self, "socket", None)
        if old_socket is not None:
            old_socket.close(linger=0)
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(f"tcp://{self.host}:{self.port}")

    def ping(self) -> bool:
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        try:
            self.call_endpoint("ping", requires_input=False)
            return True
        except zmq.error.ZMQError:
            self._init_socket()  # Recreate socket for next attempt
            return False
        finally:
            # Readiness probes should time out, but action inference keeps the
            # historical blocking behavior and may legitimately take longer.
            self.socket.setsockopt(zmq.RCVTIMEO, -1)
            self.socket.setsockopt(zmq.SNDTIMEO, -1)

    def kill_server(self):
        """
        Kill the server.
        """
        self.call_endpoint("kill", requires_input=False)

    def call_endpoint(
        self, endpoint: str, data: dict | None = None, requires_input: bool = True
    ) -> Any:
        """
        Call an endpoint on the server.

        Args:
            endpoint: The name of the endpoint.
            data: The input data for the endpoint.
            requires_input: Whether the endpoint requires input data.
        """
        request: dict = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data
        if self.api_token:
            request["api_token"] = self.api_token

        self.socket.send(MsgSerializer.to_bytes(request))
        message = self.socket.recv()
        if message == b"ERROR":
            raise RuntimeError("Server error. Make sure we are running the correct policy server.")
        response = MsgSerializer.from_bytes(message)

        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"Server error: {response['error']}")
        return response

    def __del__(self):
        """Cleanup resources on destruction"""
        socket = getattr(self, "socket", None)
        if socket is not None:
            socket.close(linger=0)
        context = getattr(self, "context", None)
        if context is not None:
            context.term()

    def get_action(
        self, batch: dict[str, Any], options: dict[str, Any] | None = None
    ) -> EasyDict:
        response = self.call_endpoint(
            "get_action", {"batch": batch, "options": options}
        )
        return EasyDict(response)

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.call_endpoint("reset", {"options": options})

    def info(self) -> dict[str, Any] | None:
        """The served checkpoint's input settings (``Policy.info`` in scripts/run_server.py); None without any."""
        return self.call_endpoint("info", requires_input=False)
