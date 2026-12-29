# Engineering Onboarding Guide

## Local Development Environment
New backend engineers install Python 3.12 or 3.13, create a virtual environment, and install editable dev dependencies before running pytest and ruff. Secrets stay exclusively in local .env files copied from .env.example and ignored by Git.

## Branching and Pull Requests
Feature branches follow the naming convention feat/short-slug, fix/short-slug, or docs/short-slug. Every pull request requires passing CI checks, zero ruff errors, and at least one peer approval before merging to main.

## Staging Deployment Windows
Standard staging deployments occur Tuesday through Thursday between 10:00 and 16:00 IST. Friday deployments are restricted to verified P1 hotfixes approved by the Engineering Manager.
