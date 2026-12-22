export const dynamic = "force-dynamic";

import { NextResponse } from "next/server";
import { GetObjectCommand, S3Client, S3ServiceException } from "@aws-sdk/client-s3";

export async function GET() {
  const accountId = process.env.R2_ACCOUNT_ID?.trim();
  const bucket = process.env.R2_BUCKET_NAME?.trim();
  const accessKeyId = process.env.R2_ACCESS_KEY_ID?.trim();
  const secretAccessKey = process.env.R2_SECRET_ACCESS_KEY?.trim();
  const headers = {
    "Content-Type": "application/pdf",
    "Content-Disposition": 'inline; filename="resume.pdf"',
  };

  try {
    if (accountId && bucket && accessKeyId && secretAccessKey) {
      const client = new S3Client({
        region: "auto",
        endpoint: `https://${accountId}.r2.cloudflarestorage.com`,
        credentials: { accessKeyId, secretAccessKey },
      });
      try {
        const object = await client.send(
          new GetObjectCommand({ Bucket: bucket, Key: "resume.pdf" }),
        );
        if (!object.Body) {
          return new NextResponse("CV unavailable", { status: 502 });
        }
        const pdf = await object.Body.transformToByteArray();
        return new Response(new Uint8Array(pdf), { headers });
      } finally {
        client.destroy();
      }
    }

    const baseUrl = process.env.R2_PUBLIC_URL?.trim();
    if (!baseUrl || new URL(baseUrl).hostname.endsWith(".r2.cloudflarestorage.com")) {
      return new NextResponse("CV unavailable", { status: 503 });
    }
    const response = await fetch(`${baseUrl.replace(/\/+$/, "")}/resume.pdf`);
    if (!response.ok || !response.body) {
      return new NextResponse("CV unavailable", {
        status: response.status === 404 ? 404 : 502,
      });
    }
    return new Response(await response.arrayBuffer(), { headers });
  } catch (error) {
    const missing = error instanceof S3ServiceException && error.name === "NoSuchKey";
    return new NextResponse("CV unavailable", { status: missing ? 404 : 502 });
  }
}
