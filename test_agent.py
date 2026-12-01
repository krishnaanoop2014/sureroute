import unittest
from unittest.mock import patch

import requests

import agent

LABELS = ["card_arrival", "card_linking"]


class AgentTests(unittest.TestCase):
    def test_valid_route(self):
        reply = {"action": "route", "label": "card_arrival"}
        self.assertEqual(agent.validate(reply, LABELS, True)["action"], "route")

    def test_invented_label_goes_to_human(self):
        reply = {"action": "route", "label": "made_up"}
        self.assertEqual(agent.validate(reply, LABELS, True)["action"], "human")

    def test_no_second_question(self):
        reply = {"action": "ask", "question": "Which card?"}
        self.assertEqual(agent.validate(reply, LABELS, False)["action"], "human")

    def test_network_error_goes_to_human(self):
        with patch("agent.requests.post", side_effect=requests.Timeout):
            self.assertEqual(agent.decide("hi", LABELS, "key")["action"], "human")


if __name__ == "__main__":
    unittest.main()
