import { NextRequest, NextResponse } from "next/server";
import { loadDashboardData } from "@/lib/runs-store";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  const modelFilter = request.nextUrl.searchParams.get("model") || undefined;
  const data = await loadDashboardData(modelFilter && modelFilter !== "all" ? modelFilter : undefined);
  return NextResponse.json(data);
}
