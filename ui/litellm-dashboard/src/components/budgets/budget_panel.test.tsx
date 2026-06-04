import * as networking from "../networking";
import { fireEvent, render, waitFor, screen } from "@testing-library/react";
import { act } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import BudgetPanel from "./budget_panel";

vi.mock("../networking", () => ({
  getBudgetListPaginated: vi.fn(),
  budgetDeleteCall: vi.fn(),
}));

describe("Budget Panel", () => {
  afterEach(() => {
    vi.clearAllMocks();
  });

  it("should render the budget panel and load budgets", async () => {
    vi.mocked(networking.getBudgetListPaginated).mockResolvedValue({
      budgets: [
        {
          budget_id: "budget-1",
          max_budget: "100",
          rpm_limit: 10,
          tpm_limit: 1000,
          updated_at: "2024-01-01T00:00:00Z",
        },
      ],
      total: 1,
      page: 1,
      page_size: 50,
      total_pages: 1,
    });

    render(<BudgetPanel accessToken="token-123" />);

    await waitFor(() => {
      expect(screen.getByText("Create a budget to assign to customers.")).toBeInTheDocument();
      expect(screen.getByText("budget-1")).toBeInTheDocument();
    });

    expect(networking.getBudgetListPaginated).toHaveBeenCalledWith(
      "token-123",
      expect.objectContaining({
        page: 1,
        page_size: 50,
        search: "",
        sort_by: "updated_at",
        sort_order: "desc",
      }),
    );
  });

  it("should paginate with next and previous buttons", async () => {
    vi.mocked(networking.getBudgetListPaginated).mockImplementation(async (_token, params) => {
      if (params.page === 2) {
        return {
          budgets: [
            {
              budget_id: "budget-page-2",
              max_budget: "200",
              rpm_limit: 20,
              tpm_limit: 2000,
              updated_at: "2024-01-02T00:00:00Z",
            },
          ],
          total: 2,
          page: 2,
          page_size: 50,
          total_pages: 2,
        };
      }
      return {
        budgets: [
          {
            budget_id: "budget-page-1",
            max_budget: "100",
            rpm_limit: 10,
            tpm_limit: 1000,
            updated_at: "2024-01-01T00:00:00Z",
          },
        ],
        total: 2,
        page: 1,
        page_size: 50,
        total_pages: 2,
      };
    });

    render(<BudgetPanel accessToken="token-123" />);

    await waitFor(() => {
      expect(screen.getByText("budget-page-1")).toBeInTheDocument();
    });

    const nextButton = screen.getByRole("button", { name: "Next" });
    act(() => {
      fireEvent.click(nextButton);
    });

    await waitFor(() => {
      expect(screen.getByText("budget-page-2")).toBeInTheDocument();
    });

    expect(networking.getBudgetListPaginated).toHaveBeenCalledWith(
      "token-123",
      expect.objectContaining({ page: 2 }),
    );

    const previousButton = screen.getByRole("button", { name: "Previous" });
    act(() => {
      fireEvent.click(previousButton);
    });

    await waitFor(() => {
      expect(screen.getByText("budget-page-1")).toBeInTheDocument();
    });
  });

  it("should reset to page 1 and include search when searching", async () => {
    vi.mocked(networking.getBudgetListPaginated).mockResolvedValue({
      budgets: [
        {
          budget_id: "budget-1",
          max_budget: "100",
          rpm_limit: 10,
          tpm_limit: 1000,
          updated_at: "2024-01-01T00:00:00Z",
        },
      ],
      total: 150,
      page: 1,
      page_size: 50,
      total_pages: 3,
    });

    render(<BudgetPanel accessToken="token-123" />);

    await waitFor(() => {
      expect(screen.getByText("budget-1")).toBeInTheDocument();
    });

    const nextButton = screen.getByRole("button", { name: "Next" });
    act(() => {
      fireEvent.click(nextButton);
    });

    const searchInput = screen.getByPlaceholderText("Search Budget ID");
    act(() => {
      fireEvent.change(searchInput, { target: { value: "budget-a" } });
    });

    const searchButton = screen.getByRole("button", { name: "Search" });
    act(() => {
      fireEvent.click(searchButton);
    });

    await waitFor(() => {
      expect(networking.getBudgetListPaginated).toHaveBeenCalledWith(
        "token-123",
        expect.objectContaining({
          page: 1,
          search: "budget-a",
        }),
      );
    });
  });

  it("should send sort params when sort options are changed", async () => {
    vi.mocked(networking.getBudgetListPaginated).mockResolvedValue({
      budgets: [
        {
          budget_id: "budget-1",
          max_budget: "100",
          rpm_limit: 10,
          tpm_limit: 1000,
          updated_at: "2024-01-01T00:00:00Z",
        },
      ],
      total: 1,
      page: 1,
      page_size: 50,
      total_pages: 1,
    });

    render(<BudgetPanel accessToken="token-123" />);

    await waitFor(() => {
      expect(screen.getByText("budget-1")).toBeInTheDocument();
    });

    const selects = screen.getAllByRole("combobox");
    const sortBySelect = selects[0];
    const sortOrderSelect = selects[1];

    act(() => {
      fireEvent.change(sortBySelect, { target: { value: "budget_id" } });
    });

    await waitFor(() => {
      expect(networking.getBudgetListPaginated).toHaveBeenCalledWith(
        "token-123",
        expect.objectContaining({
          sort_by: "budget_id",
        }),
      );
    });

    act(() => {
      fireEvent.change(sortOrderSelect, { target: { value: "asc" } });
    });

    await waitFor(() => {
      expect(networking.getBudgetListPaginated).toHaveBeenCalledWith(
        "token-123",
        expect.objectContaining({
          sort_order: "asc",
        }),
      );
    });
  });

  it("should adjust page backward after deleting last item on a page", async () => {
    vi.mocked(networking.getBudgetListPaginated).mockImplementation(async (_token, params) => {
      if (params.page === 2) {
        return {
          budgets: [
            {
              budget_id: "budget-to-delete",
              max_budget: "200",
              rpm_limit: 20,
              tpm_limit: 2000,
              updated_at: "2024-01-02T00:00:00Z",
            },
          ],
          total: 51,
          page: 2,
          page_size: 50,
          total_pages: 2,
        };
      }

      return {
        budgets: [
          {
            budget_id: "budget-page-1",
            max_budget: "100",
            rpm_limit: 10,
            tpm_limit: 1000,
            updated_at: "2024-01-01T00:00:00Z",
          },
        ],
        total: 50,
        page: 1,
        page_size: 50,
        total_pages: 1,
      };
    });
    vi.mocked(networking.budgetDeleteCall).mockResolvedValue(undefined);

    render(<BudgetPanel accessToken="token-123" />);
    await waitFor(() => {
      expect(screen.getByText("budget-page-1")).toBeInTheDocument();
    });

    const nextButton = screen.getByRole("button", { name: "Next" });
    act(() => {
      fireEvent.click(nextButton);
    });

    await waitFor(() => {
      expect(screen.getByText("budget-to-delete")).toBeInTheDocument();
    });

    const deleteButton = screen.getByTestId("delete-budget-button");
    act(() => {
      fireEvent.click(deleteButton);
    });

    await waitFor(() => {
      expect(screen.getByText("Delete Budget?")).toBeInTheDocument();
    });

    const confirmButton = screen.getByRole("button", { name: /delete/i });
    act(() => {
      fireEvent.click(confirmButton);
    });

    await waitFor(() => {
      expect(networking.budgetDeleteCall).toHaveBeenCalledWith("token-123", "budget-to-delete");
      expect(networking.getBudgetListPaginated).toHaveBeenCalledWith(
        "token-123",
        expect.objectContaining({ page: 1 }),
      );
    });
  });
});
