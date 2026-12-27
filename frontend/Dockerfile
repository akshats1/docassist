# DocAssist frontend: build with Node, serve the static files with nginx (multi-stage build).

# Stage 1: build (Node + node_modules ~ hundreds of MB; none of it ends up in the final image)
FROM node:20-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
# Relative URL: the browser calls the same origin and nginx forwards /api/ to the backend (no CORS).
ARG VITE_API_URL=/api/v1
ENV VITE_API_URL=$VITE_API_URL
RUN npm run build

# Stage 2: serve (only nginx + the built files)
FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
