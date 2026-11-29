"""Create every application table up front (idempotent), so replicas never race to create them on first use."""
from app.agent import memory
from app.tools import comms_server


def main() -> None:
    memory._init()
    comms_server._init()
    print("Application tables ready")


if __name__ == "__main__":
    main()
