# myTeam.py
# ---------
# Licensing Information: You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).

from captureAgents import CaptureAgent
from game import Directions
from util import nearestPoint
import random


def createTeam(firstIndex, secondIndex, isRed,
               first='OffensiveAgent', second='DefensiveAgent'):
    return [eval(first)(firstIndex), eval(second)(secondIndex)]


class ReflexAgent(CaptureAgent):

    def registerInitialState(self, gameState):
        self.start = gameState.getAgentPosition(self.index)
        CaptureAgent.registerInitialState(self, gameState)

        walls = gameState.getWalls()
        middle = walls.width // 2
        homeX = middle - 1 if self.red else middle

        self.homeBoundary = [
            (homeX, y)
            for y in range(1, walls.height - 1)
            if not walls[homeX][y]
        ]

        if not self.homeBoundary:
            self.homeBoundary = [self.start]

    def getSuccessor(self, gameState, action):
        successor = gameState.generateSuccessor(self.index, action)
        pos = successor.getAgentState(self.index).getPosition()

        if pos != nearestPoint(pos):
            return successor.generateSuccessor(self.index, action)

        return successor

    def distanceToHome(self, pos):
        return min(
            self.getMazeDistance(pos, home)
            for home in self.homeBoundary
        )

    def chooseBestAction(self, gameState, evaluator):
        actions = gameState.getLegalActions(self.index)

        if not actions:
            return Directions.STOP

        scored = [
            (evaluator(gameState, action), action)
            for action in actions
        ]

        bestScore = max(score for score, _ in scored)

        bestActions = [
            action
            for score, action in scored
            if score == bestScore
        ]

        return random.choice(bestActions)


class OffensiveAgent(ReflexAgent):

    def chooseAction(self, gameState):
        return self.chooseBestAction(
            gameState,
            self.evaluateAction
        )

    def evaluateAction(self, gameState, action):
        successor = self.getSuccessor(gameState, action)

        myState = successor.getAgentState(self.index)
        myPos = myState.getPosition()

        score = 0.0

        if action == Directions.STOP:
            score -= 100

        reverse = Directions.REVERSE[
            gameState.getAgentState(
                self.index
            ).configuration.direction
        ]

        if action == reverse:
            score -= 2

        oldFood = self.getFood(gameState).asList()
        food = self.getFood(successor).asList()

        oldCapsules = self.getCapsules(gameState)
        capsules = self.getCapsules(successor)

        score += 120 * (len(oldFood) - len(food))
        score += 180 * (
            len(oldCapsules) - len(capsules)
        )

        score += 150 * (
            self.getScore(successor)
            - self.getScore(gameState)
        )

        opponents = [
            successor.getAgentState(i)
            for i in self.getOpponents(successor)
        ]

        defenders = [
            enemy
            for enemy in opponents
            if not enemy.isPacman
            and enemy.getPosition() is not None
        ]

        activeDefenders = [
            enemy
            for enemy in defenders
            if enemy.scaredTimer <= 1
        ]

        nearestGhost = None

        if activeDefenders:
            nearestGhost = min(
                self.getMazeDistance(
                    myPos,
                    enemy.getPosition()
                )
                for enemy in activeDefenders
            )

        if myState.isPacman and nearestGhost is not None:
            if nearestGhost == 0:
                score -= 10000
            elif nearestGhost == 1:
                score -= 1000
            elif nearestGhost == 2:
                score -= 250
            elif nearestGhost == 3:
                score -= 60
            else:
                score += min(nearestGhost, 6) * 2

        carrying = myState.numCarrying
        foodLeft = len(food)

        shouldReturn = (
            carrying >= 4
            or foodLeft <= 2
            or (
                carrying > 0
                and nearestGhost is not None
                and nearestGhost <= 4
            )
        )

        if myState.isPacman and shouldReturn:
            score -= 12 * self.distanceToHome(myPos)
            score += 15 * carrying

        else:
            if food:
                score -= 2.0 * min(
                    self.getMazeDistance(
                        myPos,
                        pellet
                    )
                    for pellet in food
                )

            if capsules:
                capsuleDistance = min(
                    self.getMazeDistance(
                        myPos,
                        capsule
                    )
                    for capsule in capsules
                )

                if (
                    nearestGhost is not None
                    and nearestGhost <= 5
                ):
                    score -= 3.0 * capsuleDistance
                else:
                    score -= 0.3 * capsuleDistance

        return score


class DefensiveAgent(ReflexAgent):

    def registerInitialState(self, gameState):
        ReflexAgent.registerInitialState(
            self,
            gameState
        )

        centerY = (
            gameState.getWalls().height // 2
        )

        self.patrolPoint = min(
            self.homeBoundary,
            key=lambda pos: abs(
                pos[1] - centerY
            )
        )

    def chooseAction(self, gameState):
        return self.chooseBestAction(
            gameState,
            self.evaluateAction
        )

    def evaluateAction(self, gameState, action):
        successor = self.getSuccessor(
            gameState,
            action
        )

        myState = successor.getAgentState(
            self.index
        )

        myPos = myState.getPosition()

        score = 0.0

        if myState.isPacman:
            score -= 500
        else:
            score += 100

        if action == Directions.STOP:
            score -= 100

        reverse = Directions.REVERSE[
            gameState.getAgentState(
                self.index
            ).configuration.direction
        ]

        if action == reverse:
            score -= 3

        enemyStates = [
            successor.getAgentState(i)
            for i in self.getOpponents(successor)
        ]

        invaders = [
            enemy
            for enemy in enemyStates
            if enemy.isPacman
            and enemy.getPosition() is not None
        ]

        score -= 1000 * len(invaders)

        if invaders:
            nearestInvader = min(
                self.getMazeDistance(
                    myPos,
                    enemy.getPosition()
                )
                for enemy in invaders
            )

            if myState.scaredTimer > 0:
                score -= 8 * abs(
                    nearestInvader - 2
                )
            else:
                score -= 20 * nearestInvader

        else:
            defendedFood = (
                self.getFoodYouAreDefending(
                    successor
                ).asList()
            )

            target = self.patrolPoint

            if (
                defendedFood
                and len(defendedFood) <= 6
            ):
                target = min(
                    defendedFood,
                    key=lambda food:
                    self.getMazeDistance(
                        self.patrolPoint,
                        food
                    )
                )

            score -= self.getMazeDistance(
                myPos,
                target
            )

        return score
